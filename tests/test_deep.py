"""
Deep research (step 1): plan -> parallel research per sub-question -> merge.

The planner LLM and the retrieval pipeline are faked: these tests check the graph's
own job (fan-out, parallelism, merging, failures), not the pipeline (test_pipeline.py).
"""

import asyncio

import pytest

from research_agent import deep
from research_agent.config import Settings
from research_agent.models import DeepPlan, Paper, QueryPlan, ReadingList, RecentWindow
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
    """Fake planner + fake retrieval; records what the graph asked for."""

    def __init__(self, monkeypatch, subs=None, delays=None, fail=()):
        self.subs = subs or list(PAPERS)
        self.delays = delays or {}
        self.fail = set(fail)
        self.prompts: list[str] = []
        self.calls: list[tuple[str, object]] = []
        self.active = 0
        self.max_active = 0
        monkeypatch.setattr(deep, "ask_json", self.ask_json)
        monkeypatch.setattr(deep, "retrieve_reading_list", self.retrieve)

    async def ask_json(self, system, user, schema, *, cache=None, model=None):
        self.prompts.append(system)
        subs = [{"aspect": s.title(), "question": s, "purpose": "p"} for s in self.subs]
        return schema.model_validate({"sub_questions": subs, "reason": "covers it"})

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


def test_graph_shape():
    graph = deep.deep_graph().get_graph()
    edges = {(e.source, e.target) for e in graph.edges}
    assert edges == {
        ("__start__", "plan"),
        ("plan", "research"),
        ("research", "merge"),
        ("merge", "__end__"),
    }
