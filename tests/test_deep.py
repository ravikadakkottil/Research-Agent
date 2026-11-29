"""
Deep research (step 1): plan -> parallel research per sub-question -> merge.

The planner LLM and the retrieval pipeline are faked: these tests check the graph's
own job (fan-out, parallelism, merging, failures), not the pipeline (test_pipeline.py).
"""

import asyncio
import json

import pytest

from research_agent import deep
from research_agent.config import Settings
from research_agent.models import (
    DeepPlan,
    Paper,
    QueryPlan,
    ReadingList,
    RecentWindow,
    ReportFrame,
    SectionDraft,
    SubFinding,
    SubQuestion,
)
from research_agent.retrieval.selection import paper_identity


def paper(wid: str) -> Paper:
    return Paper(openalex_id=f"https://openalex.org/{wid}", title=f"Paper {wid}")


SHARED = paper("W1000003")  # chosen by sub-questions 1 and 3
PAPERS = {
    "core topic": [paper("W1000001"), paper("W1000002"), SHARED],
    "applications": [paper("W2000001")],
    "limitations": [SHARED, paper("W3000001")],
}


def reading(papers: list[Paper], shortlist: bool = True) -> ReadingList:
    return ReadingList(
        query_plan=QueryPlan(search_query="q"),
        recent_window=RecentWindow(from_year=2023, source="default", explanation=""),
        bucket_counts={"relevant": 2, "recent": 1},
        candidates=[*papers, paper(f"W9{len(papers):06d}")],  # one extra candidate each
        shortlist=list(papers) if shortlist else None,
        papers=papers,
        europepmc_status="off",
    )


class Fakes:
    """Fake planner, retrieval, section writers and assembler; records what was asked."""

    def __init__(
        self,
        monkeypatch,
        subs=None,
        delays=None,
        fail=(),
        write_fail=(),
        assemble_fail=False,
        extra_cite=None,
        messy=False,
    ):
        self.messy = messy  # write citations the way the live LLM did
        self.subs = subs or list(PAPERS)
        self.delays = delays or {}
        self.fail = set(fail)
        self.write_fail = set(write_fail)
        self.assemble_fail = assemble_fail
        self.extra_cite = extra_cite or {}  # sub-question -> an ID its writer adds
        self.prompts: list[str] = []
        self.calls: list[tuple[str, object]] = []
        self.writer_inputs: dict[str, dict] = {}
        self.assemble_input: dict | None = None
        self.active = self.max_active = 0
        self.writing = self.max_writing = 0
        monkeypatch.setattr(deep, "ask_json", self.ask_json)
        monkeypatch.setattr(deep, "retrieve_reading_list", self.retrieve)

    async def ask_json(self, system, user, schema, *, cache=None, model=None):
        if schema is SectionDraft:
            return await self.write(json.loads(user))
        if schema is ReportFrame:
            self.assemble_input = json.loads(user)
            if self.assemble_fail:
                raise ValueError("assemble broke")
            return ReportFrame(
                title="A review",
                introduction="Intro [W1000001, W1000002]." if self.messy else "Intro.",
                connections="Both build on [W1000003].",
                open_problems=["Open 1"],
            )
        self.prompts.append(system)
        subs = [{"aspect": s.title(), "question": s, "purpose": "p"} for s in self.subs]
        return schema.model_validate({"sub_questions": subs, "reason": "covers it"})

    async def write(self, payload: dict) -> SectionDraft:
        sub = payload["section_sub_question"]
        self.writer_inputs[sub] = payload
        self.writing += 1
        self.max_writing = max(self.max_writing, self.writing)
        try:
            await asyncio.sleep(0.01)
            if sub in self.write_fail:
                raise ValueError("writer broke")
            ids = [p["openalex_id"] for p in payload["papers"][:2]]
            ids += [self.extra_cite[sub]] if sub in self.extra_cite else []
            text = " ".join(f"Finding [{i}]." for i in ids)
            if self.messy:  # as in the live report: wrapped citation + an ID list
                text = f"Early work [Some title (2020) [{ids[0]}]]; later [{', '.join(ids)}]."
            return SectionDraft(text=text, key_points=[f"point about {sub}"])
        finally:
            self.writing -= 1

    async def retrieve(self, question, *, on_step, settings, client):
        self.calls.append((question, client))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            on_step("1) Plan: fake\n2) Retrieve: fake")
            await asyncio.sleep(self.delays.get(question, 0.01))
            if question in self.fail:
                raise ValueError("boom")
            return reading(PAPERS.get(question, [paper("W4000001")]))
        finally:
            self.active -= 1


CLIENT = object()  # stands in for the shared OpenAlex client


def run(**settings_overrides):
    steps: list[str] = []
    settings = Settings(**{"deep_max_sub_questions": 3, **settings_overrides})
    result = asyncio.run(
        deep.run_deep_retrieval("q", on_step=steps.append, settings=settings, client=CLIENT)
    )
    return result, steps


def test_sub_questions_are_researched_in_parallel_and_merged(monkeypatch):
    fakes = Fakes(monkeypatch)
    result, steps = run()

    # plan: the setting is in the prompt; every sub-question got one research task
    assert "at most 3 sub-questions" in " ".join(fakes.prompts[0].split())
    assert sorted(q for q, _ in fakes.calls) == sorted(PAPERS)
    assert fakes.max_active == 3  # all three ran at the same time
    assert all(client is CLIENT for _, client in fakes.calls)  # one shared client

    # merge: plan order, each paper once, and which sub-questions chose it
    assert [f.sub.question for f in result.findings] == list(PAPERS)
    ids = [p.openalex_id.rsplit("/", 1)[1] for p in result.papers]
    assert ids == ["W1000001", "W1000002", "W1000003", "W2000001", "W3000001"]
    assert result.sections_of[paper_identity(SHARED)] == [0, 2]
    assert len(result.candidates) == 5 + 3  # the 5 papers + one extra candidate each

    # progress: lines labelled per sub-question (parallel output interleaves)
    assert steps[0].startswith("Plan: 3 sub-question(s). covers it")
    assert "[2/3] Researching: applications" in steps
    assert "[2/3] 2) Retrieve: fake" in steps
    assert steps[-1].startswith("Merged: 5 unique papers (6 selected, 1 chosen by more")


def test_findings_keep_plan_order_whatever_finishes_first(monkeypatch):
    Fakes(monkeypatch, delays={"core topic": 0.05, "limitations": 0.0})
    result, _ = run()
    assert [f.index for f in result.findings] == [0, 1, 2]
    assert result.papers[0].openalex_id.endswith("W1000001")  # core topic's papers first


def test_one_failed_sub_question_does_not_sink_the_others(monkeypatch):
    Fakes(monkeypatch, fail={"applications"})
    result, steps = run()

    failed = result.findings[1]
    assert failed.reading is None and failed.error == "ValueError: boom"
    assert "[2/3] FAILED: ValueError: boom" in steps
    assert not any(p.openalex_id.endswith("W2000001") for p in result.papers)
    assert steps[-1].endswith("1 sub-question(s) failed")


def test_all_sub_questions_failing_is_an_error(monkeypatch):
    Fakes(monkeypatch, fail=set(PAPERS))
    with pytest.raises(deep.DeepResearchError, match="Every sub-question failed"):
        run()


def test_the_setting_caps_an_over_eager_planner(monkeypatch):
    fakes = Fakes(monkeypatch, subs=[f"part {i}" for i in range(5)])
    result, _ = run(deep_max_sub_questions=2)
    assert len(fakes.calls) == 2 and len(result.findings) == 2


def test_as_reading_list_scores_deep_mode_like_one_reading_list(monkeypatch):
    Fakes(monkeypatch)
    result, _ = run()
    combined = result.as_reading_list()

    assert combined.papers == result.papers
    assert combined.candidates == result.candidates
    assert combined.query_plan.search_query == "core topic | applications | limitations"
    assert combined.bucket_counts == {"relevant": 6, "recent": 3}
    assert len(combined.shortlist) == 5  # union of the shortlists, each paper once


def test_plan_validation_needs_at_least_one_sub_question():
    with pytest.raises(ValueError):
        DeepPlan.model_validate({"sub_questions": []})


# --- step 2: the report ---------------------------------------------------------------


def report(**settings_overrides):
    steps: list[str] = []
    settings = Settings(**{"deep_max_sub_questions": 3, **settings_overrides})
    result = asyncio.run(
        deep.run_deep_research("q", on_step=steps.append, settings=settings, client=CLIENT)
    )
    return result, steps


def _ids(papers) -> list[str]:
    return [p.openalex_id.rsplit("/", 1)[1] for p in papers]


def test_each_writer_sees_only_its_own_papers_and_the_report_is_grounded(monkeypatch):
    fakes = Fakes(monkeypatch)
    rep, steps = report()

    for sub, papers in PAPERS.items():  # writer input = that section's papers, nothing else
        sent = [p["openalex_id"] for p in fakes.writer_inputs[sub]["papers"]]
        assert sent == _ids(papers)
        assert fakes.writer_inputs[sub]["overall_question"] == "q"

    assert [s.question for s in rep.sections] == list(PAPERS)  # plan order
    assert rep.sections[0].text == "Finding [W1000001]. Finding [W1000002]."
    assert rep.sections[0].key_points == ["point about core topic"]
    assert all(s.unverified_ids == [] and s.error is None for s in rep.sections)

    # assemble got the section TEXTS, not the papers' abstracts
    sent = fakes.assemble_input["sections"]
    assert [s["text"] for s in sent] == [s.text for s in rep.sections]
    assert "papers" not in json.dumps(fakes.assemble_input)
    assert (rep.title, rep.introduction, rep.open_problems) == ("A review", "Intro.", ["Open 1"])

    # grounding over everything: sections + frame ("Both build on [W1000003]")
    # (each fake writer cites its first two papers: limitations cites W1000003, W3000001)
    assert _ids(rep.sources) == ["W1000001", "W1000002", "W2000001", "W1000003", "W3000001"]
    assert rep.unverified_ids == [] and rep.mislabeled == []
    assert rep.paper_count == 5 and rep.reading is not None
    assert "Assembling: title, introduction, connections, open problems" in steps
    assert "[2/3] Writing: Applications (1 papers)" in steps
    assert steps[-1] == "Grounding check: 5 cited paper(s) verified, 0 unverified"

    md = rep.to_markdown()
    assert md.startswith("# A review\n\nIntro.\n\n## 1. Core Topic")
    assert "## How the parts connect" in md and "- Open 1" in md
    assert "reading" not in rep.model_dump()  # ~100 candidates stay out of API responses


def test_messy_citations_are_normalized_before_grounding(monkeypatch):
    Fakes(monkeypatch, messy=True)
    rep, _ = report()
    assert (
        rep.sections[0].text
        == "Early work Some title (2020) [W1000001]; later [W1000001] [W1000002]."
    )
    assert rep.introduction == "Intro [W1000001] [W1000002]."
    assert rep.unverified_ids == []  # still grounded after the rewrite
    assert "W1000002" in _ids(rep.sources)


def test_a_section_citing_another_sections_paper_is_flagged(monkeypatch):
    # The applications writer never saw W1000001 (a core-topic paper): from memory.
    Fakes(monkeypatch, extra_cite={"applications": "W1000001"})
    rep, _ = report()
    assert rep.sections[1].unverified_ids == ["W1000001"]
    assert rep.unverified_ids == ["W1000001"]
    assert rep.sections[0].unverified_ids == []  # the core section cites it legitimately


def test_failed_writer_and_failed_research_become_error_sections(monkeypatch):
    fakes = Fakes(monkeypatch, fail={"limitations"}, write_fail={"applications"})
    rep, steps = report()

    core, apps, limits = rep.sections
    assert core.text and core.error is None
    assert apps.text == "" and apps.error == "ValueError: writer broke"
    assert apps.papers  # its papers are still shown
    assert limits.error == "ValueError: boom" and limits.papers == []
    assert "limitations" not in fakes.writer_inputs  # no writer for failed research
    assert [s["sub_question"] for s in fakes.assemble_input["sections"]] == ["core topic"]
    assert "[2/3] FAILED to write: ValueError: writer broke" in steps
    assert "couldn't be written: ValueError: writer broke" in rep.to_markdown()


def test_failed_assemble_keeps_the_sections(monkeypatch):
    Fakes(monkeypatch, assemble_fail=True)
    rep, steps = report()
    assert rep.title == "q"  # plain frame
    assert rep.introduction.startswith("This report covers: Core Topic; Applications")
    assert all(s.text for s in rep.sections)
    assert any(s.startswith("Assemble FAILED (ValueError: assemble broke)") for s in steps)


@pytest.mark.parametrize(("parallel", "expected"), [(1, 1), (3, 3)])
def test_writers_run_one_at_a_time_on_the_free_tier(monkeypatch, parallel, expected):
    fakes = Fakes(monkeypatch)
    report(deep_parallel_writers=parallel)
    assert fakes.max_writing == expected


def test_writer_request_is_shrunk_to_fit_the_size_budget():
    papers = [
        Paper(openalex_id=f"https://openalex.org/W5{i:06d}", title=f"T{i}", abstract="x" * 800)
        for i in range(12)
    ]
    finding = SubFinding(index=0, sub=SubQuestion(question="sub q"), reading=reading(papers))
    task = deep.WriteTask(question="q", total=1, finding=finding)

    roomy = json.loads(deep._fitted_writer_prompt(task, papers, Settings()))
    assert {len(p["abstract"]) for p in roomy["papers"]} == {800}  # 12 x 800 fits 5000

    tight = Settings(deep_writer_max_input_tokens=2500)
    fitted = json.loads(deep._fitted_writer_prompt(task, papers, tight))
    shortened = {len(p["abstract"]) for p in fitted["papers"]}
    assert max(shortened) < 800 and min(shortened) >= deep.MIN_ABSTRACT_CHARS
    assert [p["openalex_id"] for p in fitted["papers"]] == _ids(papers)  # every paper kept


def _edges(graph) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in graph.get_graph().edges}


RETRIEVAL_EDGES = {("__start__", "plan"), ("plan", "research"), ("research", "merge")}


def test_graph_shapes():
    # retrieval only (what the eval runs): no writing tokens
    assert _edges(deep.deep_graph(report=False)) == RETRIEVAL_EDGES | {("merge", "__end__")}
    # the full report
    assert _edges(deep.deep_graph()) == RETRIEVAL_EDGES | {
        ("merge", "write"),
        ("write", "assemble"),
        ("assemble", "ground"),
        ("ground", "__end__"),
    }
