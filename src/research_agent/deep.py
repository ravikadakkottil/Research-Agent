"""
Deep research, step 1: split a broad question, research the parts in parallel, merge.

    START -> plan --Send x N--> research --> merge -> END
                    (one research task per sub-question, all in parallel)

    plan      LLM: the question -> up to DEEP_MAX_SUB_QUESTIONS self-contained
              sub-questions (the first one covers the core topic / landmarks)
    research  the existing retrieval pipeline (pipeline.retrieve_reading_list: its own
              LangGraph graph, run inside this node) on ONE sub-question
    merge     every sub-question's papers, each paper once, remembering which
              sub-questions chose it (the report sections, step 2)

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

Fail-soft: one sub-question failing (rate limit, bad LLM output) is recorded as an error
and the others still count. Only if ALL fail does the run fail.

Writing the report from these papers is step 2; this module is retrieval only.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from research_agent.cache import ResponseCache
from research_agent.config import Settings, get_settings
from research_agent.llm import ask_json, create_llm_cache, describe_llm_limit
from research_agent.models import DeepPlan, DeepReadingList, Paper, SubFinding, SubQuestion
from research_agent.pipeline import retrieve_reading_list
from research_agent.prompts import DEEP_PLAN_PROMPT
from research_agent.retrieval.selection import paper_identity
from research_agent.sources.openalex import OpenAlexClient, create_openalex_client
from research_agent.tracing import observe, papers_brief, trace

StepCallback = Callable[[str], None]


class DeepResearchError(RuntimeError):
    """Every sub-question failed: there is nothing to merge."""


def _noop(_: str) -> None:
    pass


# --- state, tasks and context ---------------------------------------------------------


class DeepState(TypedDict, total=False):
    question: str
    plan: DeepPlan
    # Reducer: every parallel research task appends its finding.
    findings: Annotated[list[SubFinding], operator.add]
    result: DeepReadingList


class ResearchTask(TypedDict):
    """The input of ONE research task (sent with Send, not read from the state)."""

    index: int
    total: int
    sub: SubQuestion


@dataclass
class DeepContext:
    settings: Settings
    client: OpenAlexClient  # shared by all sub-researches: one pool, cache, limit
    llm_cache: ResponseCache | None
    on_step: StepCallback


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


# --- graph ------------------------------------------------------------------------------


@lru_cache
def deep_graph() -> CompiledStateGraph:
    g = StateGraph(DeepState, context_schema=DeepContext)
    g.add_node("plan", _node_plan)
    g.add_node("research", _node_research)
    g.add_node("merge", _node_merge)

    g.add_edge(START, "plan")
    # The router returns Send objects: the list of targets is still needed for drawing.
    g.add_conditional_edges("plan", _fan_out, ["research"])
    g.add_edge("research", "merge")
    g.add_edge("merge", END)
    return g.compile(name="deep research")


# --- public entry point ---------------------------------------------------------------


async def run_deep_retrieval(
    question: str,
    *,
    on_step: StepCallback = _noop,
    settings: Settings | None = None,
    client: OpenAlexClient | None = None,
) -> DeepReadingList:
    """Plan sub-questions, retrieve a reading list for each in parallel, merge them."""
    settings = settings or get_settings()
    with trace("deep research", input={"question": question}) as root:
        async with AsyncExitStack() as stack:
            if client is None:
                client = await stack.enter_async_context(create_openalex_client(settings))
            llm_cache = create_llm_cache(settings)
            if llm_cache:
                stack.callback(llm_cache.close)
            context = DeepContext(
                settings=settings, client=client, llm_cache=llm_cache, on_step=on_step
            )
            state = await deep_graph().ainvoke({"question": question}, context=context)
        result: DeepReadingList = state["result"]
        root.update(
            output={
                "sub_questions": [f.sub.question for f in result.findings],
                "failed": [f.index for f in result.findings if f.error],
                "papers": papers_brief(result.papers),
            }
        )
        return result
