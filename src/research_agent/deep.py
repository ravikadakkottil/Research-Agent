"""
Deep research: split a broad question, research the parts in parallel, write a report.

    START -> plan --Send x N--> research --> merge --Send x N--> write --> assemble -> ground -> END
             |______________ retrieval (step 1) _____|   |__________ report (step 2) __________|

    plan      LLM: the question -> up to DEEP_MAX_SUB_QUESTIONS self-contained
              sub-questions (the first one covers the core topic / landmarks)
    research  the existing retrieval pipeline (pipeline.retrieve_reading_list: its own
              LangGraph graph, run inside this node) on ONE sub-question
    merge     every sub-question's papers, each paper once, remembering which
              sub-questions chose it
    write     LLM, one per section: the section text from ONLY that section's ~12 papers
              (all ~26 with abstracts would exceed the 8k-token request limit)
    assemble  LLM: title, introduction, how the sections connect, open problems, from
              the section TEXTS (no abstracts: a small request)
    ground    no LLM: every [W...] must be one of the papers that part was given, and
              its label (year/title) must fit; see agent/grounding.py

Two compiled graphs from one builder: `deep_graph(report=False)` ends after merge (the
eval: retrieval only, no writing tokens); `deep_graph(report=True)` writes the report.

New LangGraph ideas here:
  - Send: a router returns [Send("research", task), ...]; LangGraph runs one
    `research` task per Send, IN PARALLEL, each with its own input (a ResearchTask,
    not the graph state).
  - A reducer collects the parallel results: each task returns
    {"findings": [its finding]}, and operator.add appends them. They arrive in
    completion order, so merge sorts them by plan index.
  - A graph inside a node: `research` awaits the pipeline's compiled retrieval graph.
    Its state (SearchState) stays private; only the ReadingList comes out.
  - `merge` runs once, after ALL research tasks: they run in the same step, and the
    research -> merge edge fires when that step is done.

Fail-soft, at every stage: a sub-question whose research fails, or a section whose
writer fails, is recorded as an error and the rest still count; if `assemble` fails, the
sections come back with a plain frame. Only if ALL research fails does the run fail.

Writers are fanned out with Send, but a semaphore lets only DEEP_PARALLEL_WRITERS (1)
run at once: on Groq's free tier the per-minute token limit fits one writer at a time.
"""

from __future__ import annotations

import asyncio
import json
import operator
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from research_agent.agent.grounding import check_citations, check_labels, normalize_citations
from research_agent.agent.history import estimate_tokens
from research_agent.cache import ResponseCache
from research_agent.config import Settings, get_settings
from research_agent.llm import ask_json, create_llm_cache, describe_llm_limit
from research_agent.models import (
    DeepPlan,
    DeepReadingList,
    DeepReport,
    Paper,
    ReportFrame,
    ReportSection,
    SectionDraft,
    SubFinding,
    SubQuestion,
)
from research_agent.pipeline import retrieve_reading_list
from research_agent.prompts import DEEP_ASSEMBLE_PROMPT, DEEP_PLAN_PROMPT, DEEP_SECTION_PROMPT
from research_agent.retrieval.selection import paper_identity
from research_agent.sources.openalex import OpenAlexClient, create_openalex_client, short_id
from research_agent.tracing import current_trace_url, observe, papers_brief, score_trace, trace

MIN_ABSTRACT_CHARS = 150  # the size guard never shortens abstracts below this

StepCallback = Callable[[str], None]


class DeepResearchError(RuntimeError):
    """Every sub-question failed: there is nothing to merge."""


def _noop(_: str) -> None:
    pass


# --- state, tasks and context ---------------------------------------------------------


class DeepState(TypedDict, total=False):
    question: str
    plan: DeepPlan
    # Reducers: every parallel task appends its own result.
    findings: Annotated[list[SubFinding], operator.add]
    result: DeepReadingList
    sections: Annotated[list[ReportSection], operator.add]
    frame: ReportFrame
    report: DeepReport


class ResearchTask(TypedDict):
    """The input of ONE research task (sent with Send, not read from the state)."""

    index: int
    total: int
    sub: SubQuestion


class WriteTask(TypedDict):
    """The input of ONE section writer: its sub-question and ONLY its own papers."""

    question: str  # the overall question, for context
    total: int
    finding: SubFinding


@dataclass
class DeepContext:
    settings: Settings
    client: OpenAlexClient  # shared by all sub-researches: one pool, cache, limit
    llm_cache: ResponseCache | None
    on_step: StepCallback
    # Created per run (it belongs to the running event loop): limits parallel writers.
    writers: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))


Ctx = Runtime[DeepContext]


# --- planning ---------------------------------------------------------------------------


async def generate_deep_plan(
    question: str, *, max_sub: int, cache: ResponseCache | None = None
) -> DeepPlan:
    plan = await ask_json(DEEP_PLAN_PROMPT.format(max_sub=max_sub), question, DeepPlan, cache=cache)
    # The LLM may over-deliver; the setting is the limit (and the token budget).
    return plan.model_copy(update={"sub_questions": plan.sub_questions[:max_sub]})


# --- nodes ------------------------------------------------------------------------------


async def _node_plan(state: DeepState, runtime: Ctx) -> dict:
    ctx = runtime.context
    with observe("deep plan", input={"question": state["question"]}) as obs:
        plan = await generate_deep_plan(
            state["question"],
            max_sub=ctx.settings.deep_max_sub_questions,
            cache=ctx.llm_cache,
        )
        obs.update(output=plan.model_dump())
    ctx.on_step(f"Plan: {len(plan.sub_questions)} sub-question(s). {plan.reason}")
    for i, sub in enumerate(plan.sub_questions, start=1):
        ctx.on_step(f"  [{i}] {sub.aspect}: {sub.question}")
    return {"plan": plan}


def _fan_out(state: DeepState) -> list[Send]:
    """One parallel `research` task per sub-question."""
    subs = state["plan"].sub_questions
    return [
        Send("research", ResearchTask(index=i, total=len(subs), sub=sub))
        for i, sub in enumerate(subs)
    ]


async def _node_research(task: ResearchTask, runtime: Ctx) -> dict:
    ctx = runtime.context
    i, sub = task["index"], task["sub"]
    prefix = f"[{i + 1}/{task['total']}] "  # parallel output interleaves: label each line

    def step(message: str) -> None:
        for line in message.strip().splitlines():
            ctx.on_step(prefix + line)

    step(f"Researching: {sub.question}")
    try:
        reading = await retrieve_reading_list(
            sub.question, on_step=step, settings=ctx.settings, client=ctx.client
        )
    except Exception as exc:  # noqa: BLE001 - one failed part must not sink the others
        error = describe_llm_limit(exc) or f"{type(exc).__name__}: {exc}"
        step(f"FAILED: {error}")
        return {"findings": [SubFinding(index=i, sub=sub, error=error)]}
    step(f"Done: {len(reading.papers)} papers selected from {len(reading.candidates)}")
    return {"findings": [SubFinding(index=i, sub=sub, reading=reading)]}


def _merge_papers(groups: list[tuple[int, list[Paper]]]) -> tuple[list[Paper], dict]:
    """Each paper once (first occurrence wins), plus which groups contained it."""
    unique: dict[str, Paper] = {}
    sections: dict[str, list[int]] = {}
    for index, papers in groups:
        for p in papers:
            key = paper_identity(p)
            unique.setdefault(key, p)
            if index not in sections.setdefault(key, []):
                sections[key].append(index)
    return list(unique.values()), sections


async def _node_merge(state: DeepState, runtime: Ctx) -> dict:
    ctx = runtime.context
    findings = sorted(state.get("findings", []), key=lambda f: f.index)
    done = [f for f in findings if f.reading is not None]
    if not done:
        errors = "; ".join(f"[{f.index + 1}] {f.error}" for f in findings)
        raise DeepResearchError(f"Every sub-question failed: {errors}")

    with observe(
        "merge", input={"sub_questions": len(findings), "failed": len(findings) - len(done)}
    ) as obs:
        papers, sections = _merge_papers([(f.index, f.reading.papers) for f in done])
        candidates, _ = _merge_papers([(f.index, f.reading.candidates) for f in done])
        shared = sum(1 for idx in sections.values() if len(idx) > 1)
        obs.update(output={"papers": papers_brief(papers), "in_several_sections": shared})

    selected = sum(len(f.reading.papers) for f in done)
    ctx.on_step(
        f"Merged: {len(papers)} unique papers ({selected} selected, {shared} chosen by "
        f"more than one sub-question), {len(candidates)} unique candidates"
        + (
            f"; {len(findings) - len(done)} sub-question(s) failed"
            if len(done) < len(findings)
            else ""
        )
    )
    result = DeepReadingList(
        question=state["question"],
        plan=state["plan"],
        findings=findings,
        papers=papers,
        candidates=candidates,
        sections_of=sections,
    )
    return {"result": result}


# --- report: write (one per section) --------------------------------------------------


def _fan_out_writers(state: DeepState) -> list[Send]:
    """One `write` task per section (failed research too: it becomes an error section)."""
    findings = state["result"].findings
    return [
        Send("write", WriteTask(question=state["question"], total=len(findings), finding=f))
        for f in findings
    ]


def _citable(papers: list[Paper]) -> list[Paper]:
    """Only papers with an OpenAlex ID can be cited as [W...] (and checked)."""
    return [p for p in papers if p.openalex_id]


def _writer_prompt(task: WriteTask, papers: list[Paper], abstract_chars: int) -> str:
    sub = task["finding"].sub
    listing = [
        {
            "openalex_id": short_id(p.openalex_id),  # the exact form to cite: W123
            "title": p.title,
            "year": p.year,
            "authors": p.authors[:3],
            "cited_by_count": p.cited_by_count,
            "abstract": p.abstract[:abstract_chars],
        }
        for p in papers
    ]
    return json.dumps(
        {
            "overall_question": task["question"],
            "section_sub_question": sub.question,
            "section_purpose": sub.purpose,
            "papers": listing,
        },
        ensure_ascii=False,
    )


def _fitted_writer_prompt(task: WriteTask, papers: list[Paper], settings: Settings) -> str:
    """The writer's request, with abstracts shortened until it fits the size budget."""
    chars = settings.abstract_chars_for_llm
    while True:
        prompt = _writer_prompt(task, papers, chars)
        size = estimate_tokens(
            [
                {"role": "system", "content": DEEP_SECTION_PROMPT},
                {"role": "user", "content": prompt},
            ]
        )
        if size <= settings.deep_writer_max_input_tokens or chars <= MIN_ABSTRACT_CHARS:
            return prompt
        chars = max(MIN_ABSTRACT_CHARS, int(chars * 0.7))


async def _node_write(task: WriteTask, runtime: Ctx) -> dict:
    ctx = runtime.context
    finding = task["finding"]
    i, sub = finding.index, finding.sub
    prefix = f"[{i + 1}/{task['total']}] "
    section = ReportSection(index=i, aspect=sub.aspect, question=sub.question)
    if finding.reading is None:  # its research failed: nothing to write from
        return {"sections": [section.model_copy(update={"error": finding.error})]}

    papers = _citable(finding.reading.papers)
    section.papers = papers
    async with ctx.writers:  # free tier: one writer at a time (DEEP_PARALLEL_WRITERS)
        ctx.on_step(f"{prefix}Writing: {sub.aspect or sub.question} ({len(papers)} papers)")
        try:
            with observe(f"write: {sub.aspect or i + 1}", input={"papers": len(papers)}) as obs:
                prompt = _fitted_writer_prompt(task, papers, ctx.settings)
                draft = await ask_json(
                    DEEP_SECTION_PROMPT, prompt, SectionDraft, cache=ctx.llm_cache
                )
                obs.update(output={"words": len(draft.text.split())})
        except Exception as exc:  # noqa: BLE001 - one failed section must not sink the report
            error = describe_llm_limit(exc) or f"{type(exc).__name__}: {exc}"
            ctx.on_step(f"{prefix}FAILED to write: {error}")
            return {"sections": [section.model_copy(update={"error": error})]}
    ctx.on_step(f"{prefix}Written: {len(draft.text.split())} words")
    update = {
        "text": normalize_citations(draft.text),  # "[W1]" only, before grounding and display
        "key_points": [normalize_citations(k) for k in draft.key_points],
    }
    return {"sections": [section.model_copy(update=update)]}


# --- report: assemble + ground ----------------------------------------------------------


def _fallback_frame(question: str, sections: list[ReportSection]) -> ReportFrame:
    covered = "; ".join(s.aspect or s.question for s in sections)
    return ReportFrame(title=question, introduction=f"This report covers: {covered}.")


async def _node_assemble(state: DeepState, runtime: Ctx) -> dict:
    ctx = runtime.context
    sections = sorted(state.get("sections", []), key=lambda s: s.index)
    written = [s for s in sections if s.text]
    if not written:
        ctx.on_step("Assemble skipped: no section could be written")
        return {"frame": _fallback_frame(state["question"], sections)}

    ctx.on_step("Assembling: title, introduction, connections, open problems")
    prompt = json.dumps(
        {
            "overall_question": state["question"],
            "sections": [
                {
                    "aspect": s.aspect,
                    "sub_question": s.question,
                    "text": s.text,
                    "key_points": s.key_points,
                }
                for s in written
            ],
        },
        ensure_ascii=False,
    )
    try:
        with observe("assemble", input={"sections": len(written)}):
            frame = await ask_json(DEEP_ASSEMBLE_PROMPT, prompt, ReportFrame, cache=ctx.llm_cache)
    except Exception as exc:  # noqa: BLE001 - keep the written sections
        error = describe_llm_limit(exc) or f"{type(exc).__name__}: {exc}"
        ctx.on_step(f"Assemble FAILED ({error}): the sections are kept with a plain frame")
        return {"frame": _fallback_frame(state["question"], sections)}
    frame = frame.model_copy(
        update={
            "introduction": normalize_citations(frame.introduction),
            "connections": normalize_citations(frame.connections),
            "open_problems": [normalize_citations(p) for p in frame.open_problems],
        }
    )
    return {"frame": frame}


def _seen(papers: list[Paper]) -> dict[str, Paper]:
    return {short_id(p.openalex_id): p for p in papers if p.openalex_id}


def _ground_report(
    sections: list[ReportSection], frame: ReportFrame, all_papers: list[Paper]
) -> tuple[list[ReportSection], list[Paper], list[str], list]:
    """
    Each section may cite only the papers ITS writer was given: an ID from another
    section was never shown to that writer, so it came from memory. The frame (written
    from the section texts) may cite any retrieved paper.
    """
    sources: dict[str, Paper] = {}
    unverified: list[str] = []
    mislabeled: list = []
    checked = []
    parts = [(s, s.text, _seen(s.papers)) for s in sections]
    frame_text = "\n\n".join([frame.introduction, frame.connections, *frame.open_problems])
    parts.append((None, frame_text, _seen(all_papers)))
    for section, text, seen in parts:
        found, missing = check_citations(text, seen)
        for p in found:
            sources.setdefault(paper_identity(p), p)
        unverified += [m for m in missing if m not in unverified]
        known = {m.paper_id for m in mislabeled}
        mislabeled += [m for m in check_labels(text, seen) if m.paper_id not in known]
        if section is not None:
            checked.append(section.model_copy(update={"unverified_ids": missing}))
    return checked, list(sources.values()), unverified, mislabeled


async def _node_ground(state: DeepState, runtime: Ctx) -> dict:
    ctx = runtime.context
    reading = state["result"]
    frame = state["frame"]
    sections = sorted(state.get("sections", []), key=lambda s: s.index)
    with observe("grounding check", input={"papers": len(reading.papers)}) as obs:
        sections, sources, unverified, mislabeled = _ground_report(sections, frame, reading.papers)
        obs.update(
            output={
                "verified": len(sources),
                "unverified": unverified,
                "mislabeled": [m.model_dump() for m in mislabeled],
            },
            level="WARNING" if unverified or mislabeled else "DEFAULT",
        )
    ctx.on_step(
        f"Grounding check: {len(sources)} cited paper(s) verified, "
        f"{len(unverified)} unverified{' ' + ', '.join(unverified) if unverified else ''}"
        + (f", {len(mislabeled)} mislabeled" if mislabeled else "")
    )
    report = DeepReport(
        question=state["question"],
        title=frame.title,
        introduction=frame.introduction,
        sections=sections,
        connections=frame.connections,
        open_problems=frame.open_problems,
        sources=sources,
        unverified_ids=unverified,
        mislabeled=mislabeled,
        paper_count=len(reading.papers),
        reading=reading,
    )
    return {"report": report}


# --- graph ------------------------------------------------------------------------------


@lru_cache
def deep_graph(report: bool = True) -> CompiledStateGraph:
    """report=False: retrieval only (plan, research, merge), what the eval scores."""
    g = StateGraph(DeepState, context_schema=DeepContext)
    g.add_node("plan", _node_plan)
    g.add_node("research", _node_research)
    g.add_node("merge", _node_merge)

    g.add_edge(START, "plan")
    # The router returns Send objects: the list of targets is still needed for drawing.
    g.add_conditional_edges("plan", _fan_out, ["research"])
    g.add_edge("research", "merge")
    if not report:
        g.add_edge("merge", END)
        return g.compile(name="deep retrieval")

    g.add_node("write", _node_write)
    g.add_node("assemble", _node_assemble)
    g.add_node("ground", _node_ground)
    g.add_conditional_edges("merge", _fan_out_writers, ["write"])
    g.add_edge("write", "assemble")  # runs once, after ALL writers
    g.add_edge("assemble", "ground")
    g.add_edge("ground", END)
    return g.compile(name="deep research")


# --- public entry point ---------------------------------------------------------------


async def _invoke(
    question: str,
    *,
    report: bool,
    on_step: StepCallback,
    settings: Settings,
    client: OpenAlexClient | None,
) -> DeepState:
    async with AsyncExitStack() as stack:
        if client is None:
            client = await stack.enter_async_context(create_openalex_client(settings))
        llm_cache = create_llm_cache(settings)
        if llm_cache:
            stack.callback(llm_cache.close)
        context = DeepContext(
            settings=settings,
            client=client,
            llm_cache=llm_cache,
            on_step=on_step,
            writers=asyncio.Semaphore(max(1, settings.deep_parallel_writers)),
        )
        return await deep_graph(report).ainvoke({"question": question}, context=context)


async def run_deep_retrieval(
    question: str,
    *,
    on_step: StepCallback = _noop,
    settings: Settings | None = None,
    client: OpenAlexClient | None = None,
) -> DeepReadingList:
    """Plan sub-questions, retrieve a reading list for each in parallel, merge them."""
    settings = settings or get_settings()
    with trace("deep retrieval", input={"question": question}) as root:
        state = await _invoke(
            question, report=False, on_step=on_step, settings=settings, client=client
        )
        result: DeepReadingList = state["result"]
        root.update(
            output={
                "sub_questions": [f.sub.question for f in result.findings],
                "failed": [f.index for f in result.findings if f.error],
                "papers": papers_brief(result.papers),
            }
        )
        return result


async def run_deep_research(
    question: str,
    *,
    on_step: StepCallback = _noop,
    settings: Settings | None = None,
    client: OpenAlexClient | None = None,
) -> DeepReport:
    """The whole deep-research run: sub-questions, parallel retrieval, a checked report."""
    settings = settings or get_settings()
    with trace("deep research", as_type="chain", input={"question": question}) as root:
        state = await _invoke(
            question, report=True, on_step=on_step, settings=settings, client=client
        )
        report: DeepReport = state["report"]
        root.update(
            output={
                "title": report.title,
                "sections": [s.aspect for s in report.sections],
                "failed_sections": [s.index for s in report.sections if s.error],
                "sources": len(report.sources),
                "unverified_ids": report.unverified_ids,
            }
        )
        # Same scores as the agent: filter bad runs in Langfuse.
        score_trace("verified_citations", len(report.sources))
        score_trace("unverified_citations", len(report.unverified_ids))
        score_trace("mislabeled_citations", len(report.mislabeled))
        if url := await current_trace_url():
            on_step(f"Trace: {url}")
        return report
