"""
The tool-calling agent, as a LangGraph graph:

    START -> llm --(tool calls?)--> tools --(steps left, fits?)--> llm  (the loop)
              |                       +--(history too long)--> finish -> ground
              |                       +--(no steps left)--> out_of_steps -> END
              +--(final answer)--> ground -> END

    llm           one LLM turn: sees messages + tool schemas, may request tools.
                  Older tool results are shortened first if the history is too long
                  (agent/history.py).
    tools         runs the requested tools in parallel, appends one result per call
    finish        the history won't fit even shortened: one last LLM call without
                  tools ("answer now with what you have")
    ground        checks the answer's [W...] IDs against what the tools returned
    out_of_steps  MAX_AGENT_STEPS reached without a final answer

State holds what changes during a run (the message history, the step count, the
result). Context holds what doesn't (settings, LLM client, tools, progress callback).
`research-agent --graph agent` prints the graph as Mermaid.
"""

from __future__ import annotations

import asyncio
import operator
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from research_agent.agent.grounding import (
    check_citations,
    check_labels,
    describe_mismatch,
    normalize_citations,
)
from research_agent.agent.history import estimate_tokens, fit_history
from research_agent.agent.tools import TOOL_SCHEMAS, AgentTools
from research_agent.config import Settings, get_settings
from research_agent.llm import EmptyAnswerError, get_client, usage_details
from research_agent.models import AgentResult, Paper
from research_agent.prompts import AGENT_FINISH_PROMPT, AGENT_PROMPT
from research_agent.sources.openalex import create_openalex_client
from research_agent.tracing import current_trace_url, observe, score_trace, trace

PREVIEW_CHARS = 400
EMPTY_ANSWER_MESSAGE = (
    "The model used its whole output budget reasoning and wrote no answer, even on a "
    "retry. Try again, or ask a narrower question."
)
STOPPED_ANSWER = (
    "Stopped: reached MAX_AGENT_STEPS without a final answer. "
    "Try a narrower question, or raise MAX_AGENT_STEPS in .env."
)


def _noop(_: str) -> None:
    pass


# --- state and context ----------------------------------------------------------------


class AgentState(TypedDict, total=False):
    # A REDUCER: nodes return only their NEW messages and LangGraph appends them
    # (operator.add on lists). Without it, each node would have to return the whole
    # history, and a node that forgot one message would silently drop it.
    messages: Annotated[list[dict[str, Any]], operator.add]
    step: int  # LLM turns taken so far
    result: AgentResult


@dataclass
class AgentContext:
    settings: Settings
    llm: Any  # the Groq client
    tools: AgentTools  # also remembers every paper it returned (tools.seen)
    on_step: Callable[[str], None]


Ctx = Runtime[AgentContext]


# --- nodes ----------------------------------------------------------------------------


def _assistant_message_to_dict(message: Any) -> dict[str, Any]:
    """
    Echo the assistant's tool request back into history.

    The API requires: assistant message WITH tool_calls, followed by one
    role="tool" message per call id.
    """
    payload: dict[str, Any] = {"role": "assistant", "content": message.content}
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in message.tool_calls
        ]
    return payload


def _fitted(state: AgentState, ctx: AgentContext, *, keep_latest: bool) -> list[dict]:
    """The history to SEND: older tool results shortened if it's over budget."""
    full = state["messages"]
    sent = fit_history(full, ctx.settings.agent_max_input_tokens, keep_latest=keep_latest)
    if shortened := sum(a is not b for a, b in zip(full, sent, strict=True)):
        ctx.on_step(
            f"History shortened: {shortened} older tool result(s) reduced to "
            f"IDs + titles (~{estimate_tokens(full)} -> ~{estimate_tokens(sent)} tokens)"
        )
    return sent


def _is_empty(message: dict[str, Any]) -> bool:
    """Neither a tool call nor any answer text: the model said nothing."""
    return not message.get("tool_calls") and not (message.get("content") or "").strip()


async def _call_llm(
    ctx: AgentContext, name: str, messages: list[dict], *, tool_choice: str
) -> dict[str, Any]:
    """
    One agent LLM call. If the reply is EMPTY, ask once more with low reasoning effort.

    gpt-oss "thinks" before answering, and the thinking counts as output tokens. On a
    question that needs a lot of it, all of agent_max_output_tokens can go to thinking:
    the reply then has no tool call and no text. Asking again with
    reasoning_effort="low" leaves room for the actual answer.
    """
    s = ctx.settings
    message: dict[str, Any] = {}
    for attempt, effort in enumerate((None, "low")):
        extra: dict[str, Any] = {"reasoning_effort": effort} if effort else {}
        with observe(
            name if attempt == 0 else f"{name} (retry, low reasoning)",
            as_type="generation",
            model=s.llm_model,
            model_parameters={
                "temperature": s.llm_temperature,
                "tool_choice": tool_choice,
                "max_completion_tokens": s.agent_max_output_tokens,
                **extra,
            },
            input=messages,
        ) as gen:
            completion = await ctx.llm.chat.completions.create(
                model=s.llm_model,
                messages=messages,
                tools=TOOL_SCHEMAS,  # what the model may call
                tool_choice=tool_choice,  # "auto": call a tool OR answer; "none": must answer
                temperature=s.llm_temperature,
                max_completion_tokens=s.agent_max_output_tokens,
                **extra,
            )
            choice = completion.choices[0]
            message = _assistant_message_to_dict(choice.message)
            gen.update(output=message, usage_details=usage_details(completion))
            if _is_empty(message):
                gen.update(level="WARNING", status_message="empty reply")
        if not _is_empty(message):
            return message
        if attempt == 0:
            why = getattr(choice, "finish_reason", None)
            ctx.on_step(
                f"The model wrote no answer (stopped: {why or 'unknown'}; its reasoning "
                "probably used the whole output budget). Retrying with low reasoning effort..."
            )
    return message  # still empty: _node_ground turns that into a clear error


async def _node_llm(state: AgentState, runtime: Ctx) -> dict:
    ctx = runtime.context
    step = state.get("step", 0) + 1
    ctx.on_step(f"\n--- Agent step {step}/{ctx.settings.max_agent_steps} ---")
    sent = _fitted(state, ctx, keep_latest=True)
    message = await _call_llm(ctx, f"agent step {step}", sent, tool_choice="auto")
    return {"messages": [message], "step": step}


async def _node_finish(state: AgentState, runtime: Ctx) -> dict:
    """Too long for another tool round: ask for the answer with what's there."""
    ctx = runtime.context
    ctx.on_step("\n--- Wrapping up: the history is at its size limit ---")
    sent = [
        *_fitted(state, ctx, keep_latest=False),  # now the newest results may shrink too
        {"role": "user", "content": AGENT_FINISH_PROMPT},
    ]
    # tools stay declared (the history contains tool calls), but none may be called
    message = await _call_llm(ctx, "agent finish", sent, tool_choice="none")
    message.pop("tool_calls", None)  # ground reads the content; never loop again
    return {"messages": [message], "step": state["step"] + 1}


async def _traced_tool(tools: AgentTools, call: dict[str, Any]) -> str:
    name, args = call["function"]["name"], call["function"]["arguments"]
    with observe(f"tool: {name}", as_type="tool", input=args) as obs:
        result = await tools.execute(name, args)
        obs.update(output=result)
        return result


async def _node_tools(state: AgentState, runtime: Ctx) -> dict:
    ctx = runtime.context
    calls = state["messages"][-1]["tool_calls"]
    ctx.on_step(f"Tool selection: {len(calls)} call(s)")
    for call in calls:
        ctx.on_step(f"  -> {call['function']['name']}({call['function']['arguments']})")

    # If the model asks for several tools at once, run them in parallel.
    results = await asyncio.gather(*(_traced_tool(ctx.tools, call) for call in calls))

    replies = []
    for call, result in zip(calls, results, strict=True):
        name = call["function"]["name"]
        preview = result if len(result) < PREVIEW_CHARS else result[:PREVIEW_CHARS] + "..."
        ctx.on_step(f"     {name} result: {preview}")
        replies.append(
            {"role": "tool", "tool_call_id": call["id"], "name": name, "content": result}
        )
    return {"messages": replies}


async def _node_ground(state: AgentState, runtime: Ctx) -> dict:
    """Check the answer's [W...] citations against what the tools actually returned."""
    ctx = runtime.context
    ctx.on_step("No tool call -> final answer.")
    # "[W1, W2]" / "[Title [W1]]" -> "[W1] [W2]" / "Title [W1]": what the UI links and checks
    answer = normalize_citations(state["messages"][-1]["content"] or "")
    if not answer.strip():  # even the low-effort retry said nothing: never "succeed" blank
        raise EmptyAnswerError(EMPTY_ANSWER_MESSAGE)
    with observe("grounding check", input={"papers_seen": len(ctx.tools.seen)}) as obs:
        sources, unverified = check_citations(answer, ctx.tools.seen)
        mislabeled = check_labels(answer, ctx.tools.seen)
        obs.update(
            output={
                "verified": [p.title for p in sources],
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
    for m in mislabeled:
        ctx.on_step(f"  ! {m.paper_id}: {describe_mismatch(m)}")
    return {
        "result": AgentResult(
            answer=answer, sources=sources, unverified_ids=unverified, mislabeled=mislabeled
        )
    }


async def _node_out_of_steps(state: AgentState, runtime: Ctx) -> dict:
    return {"result": AgentResult(answer=STOPPED_ANSWER)}


# --- routing --------------------------------------------------------------------------


def _route_after_llm(state: AgentState) -> str:
    return "tools" if state["messages"][-1].get("tool_calls") else "ground"


def _route_after_tools(state: AgentState, runtime: Ctx) -> str:
    s = runtime.context.settings
    if state["step"] >= s.max_agent_steps:
        return "out_of_steps"
    # Would the next request fit, after shortening the older tool results?
    fitted = fit_history(state["messages"], s.agent_max_input_tokens)
    return "llm" if estimate_tokens(fitted) <= s.agent_max_input_tokens else "finish"


# --- graph ----------------------------------------------------------------------------


@lru_cache
def agent_graph() -> CompiledStateGraph:
    """Built once; per-run data goes in through the input state and the context."""
    g = StateGraph(AgentState, context_schema=AgentContext)
    g.add_node("llm", _node_llm)
    g.add_node("tools", _node_tools)
    g.add_node("finish", _node_finish)
    g.add_node("ground", _node_ground)
    g.add_node("out_of_steps", _node_out_of_steps)

    g.add_edge(START, "llm")
    g.add_conditional_edges("llm", _route_after_llm, ["tools", "ground"])
    g.add_conditional_edges("tools", _route_after_tools, ["llm", "finish", "out_of_steps"])
    g.add_edge("finish", "ground")
    g.add_edge("ground", END)
    g.add_edge("out_of_steps", END)
    return g.compile(name="agent")


def _recursion_limit(max_agent_steps: int) -> int:
    # LangGraph stops any run after `recursion_limit` node executions (default 25)
    # as a guard against endless loops. Each agent step is 2 nodes (llm + tools),
    # plus the final node, so the default would cut off MAX_AGENT_STEPS above ~11.
    # Our own step limit is the real guard; this just has to stay out of its way.
    return 2 * max_agent_steps + 5


# --- public entry point ---------------------------------------------------------------


async def run_tool_agent(
    user_question: str,
    *,
    on_step: Callable[[str], None] = _noop,
    settings: Settings | None = None,
    history: list[dict[str, str]] | None = None,
    known_papers: list[Paper] | None = None,
) -> AgentResult:
    """
    history       the chat memory as messages (chat/context.py), placed between the
                  system prompt and the question: optionally a system message with a
                  summary of older turns, then the recent turns as user/assistant pairs
    known_papers  papers the conversation's answers cited: pre-loaded into tools.seen,
                  so citing one again in a follow-up counts as verified (0 prompt tokens)
    """
    settings = settings or get_settings()
    # One "agent" trace per question: each LLM turn is a generation, each tool call
    # a "tool" observation, so the trace reads like the agent's reasoning log.
    with trace("agent", as_type="agent", input={"question": user_question}) as root:
        result = await _run(user_question, settings, on_step, history or [], known_papers or [])
        root.update(
            output={
                "answer": result.answer,
                "sources": [p.title for p in result.sources],
                "unverified_ids": result.unverified_ids,
            }
        )
        # Scores make bad runs searchable in Langfuse (filter: unverified_citations > 0).
        score_trace("verified_citations", len(result.sources))
        score_trace("unverified_citations", len(result.unverified_ids))
        score_trace("mislabeled_citations", len(result.mislabeled))
        if url := await current_trace_url():
            on_step(f"Trace: {url}")
        return result


async def _run(
    user_question: str,
    settings: Settings,
    on_step: Callable[[str], None],
    history: list[dict[str, str]],
    known_papers: list[Paper],
) -> AgentResult:
    async with create_openalex_client(settings) as client:
        tools = AgentTools(client, default_limit=settings.agent_default_limit)
        tools.remember(known_papers)
        if history:
            recent = sum(m["role"] == "user" for m in history)
            summary = " + a summary of older turns" if history[0]["role"] == "system" else ""
            on_step(
                f"Conversation context: {recent} recent turn(s){summary}, "
                f"{len(tools.seen)} known paper(s)"
            )
        context = AgentContext(settings=settings, llm=get_client(), tools=tools, on_step=on_step)
        state = await agent_graph().ainvoke(
            {
                "messages": [
                    {"role": "system", "content": AGENT_PROMPT},
                    *history,
                    {"role": "user", "content": user_question},
                ]
            },
            context=context,
            config={"recursion_limit": _recursion_limit(settings.max_agent_steps)},
        )
    return state["result"]
