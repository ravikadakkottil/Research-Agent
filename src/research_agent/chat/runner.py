"""
One chat turn: save the question, run the chosen mode with the conversation's memory,
save the answer.

    store.messages(conv) -> build_memory (summary of older turns + recent digests + papers)
        -> agent: history + known papers
           pipeline / deep: rewrite_followup
    -> run the mode -> store the assistant message (with the full result JSON)

The outcome is ALWAYS saved, so a conversation never silently loses a question:
  ok           the result (reading list / agent answer / deep report)
  failed       the error, as the user saw it (rate limit, bad LLM output, ...)
  interrupted  the browser closed the stream: the job was cancelled (no tokens wasted
               on an answer nobody sees), and the question stays in the history

All of a conversation's traces share one Langfuse session: the conversation's random id.
The user's email is NOT sent to Langfuse.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from research_agent.agent.loop import run_tool_agent
from research_agent.api.schemas import AgentAnswer
from research_agent.cache import ResponseCache
from research_agent.chat.context import agent_history, rewrite_followup
from research_agent.chat.memory import Memory, build_memory
from research_agent.chat.store import ChatStore, Conversation, Message, Mode, title_from
from research_agent.config import Settings
from research_agent.deep import run_deep_research
from research_agent.llm import create_llm_cache, describe_llm_limit
from research_agent.pipeline import run_paper_search
from research_agent.sources.openalex import OpenAlexClient
from research_agent.tracing import trace

INTERRUPTED = "Interrupted: stopped (Stop, or the page was left) before the answer was ready."


async def _standalone(
    text: str,
    memory: Memory,
    settings: Settings,
    on_step: Callable[[str], None],
    cache: ResponseCache | None,
) -> str | None:
    """Pipeline / deep take one question: rewrite a follow-up. None = not a follow-up."""
    if memory.empty:
        return None
    question = await rewrite_followup(
        text,
        memory.recent,
        answer_chars=settings.chat_context_answer_chars,
        summary=memory.summary,
        cache=cache,
    )
    if question != text:
        on_step(f"Follow-up rewritten as a standalone question: {question}")
    return question


async def _run_mode(
    mode: Mode,
    text: str,
    memory: Memory,
    *,
    settings: Settings,
    client: OpenAlexClient | None,
    on_step: Callable[[str], None],
    cache: ResponseCache | None,
) -> tuple[str | None, str, dict[str, Any]]:
    """(standalone question or None, answer text for the message row, result JSON)."""
    if mode == "agent":
        result = await run_tool_agent(
            text,
            on_step=on_step,
            settings=settings,
            history=agent_history(
                memory.recent, settings.chat_context_answer_chars, summary=memory.summary
            ),
            known_papers=memory.papers,
        )
        payload = AgentAnswer(question=text, **result.model_dump()).model_dump(mode="json")
        return None, result.answer, payload

    standalone = await _standalone(text, memory, settings, on_step, cache)
    question = standalone or text
    if mode == "deep":
        report = await run_deep_research(
            question, on_step=on_step, settings=settings, client=client
        )
        return standalone, report.title, report.model_dump(mode="json")
    search = await run_paper_search(question, on_step=on_step, settings=settings, client=client)
    return standalone, search.summary.answer, search.model_dump(mode="json")


async def run_turn(
    store: ChatStore,
    user_id: int,
    conversation: Conversation,
    mode: Mode,
    text: str,
    *,
    settings: Settings,
    client: OpenAlexClient | None = None,
    on_step: Callable[[str], None] = lambda _: None,
) -> dict[str, Any]:
    """Run one message; returns {"conversation", "user_message", "message"} as JSON."""
    earlier = store.messages(conversation.id)
    if not earlier and conversation.title == "New chat":  # named after its first question
        store.rename_conversation(user_id, conversation.id, title_from(text))
    user_message = store.add_message(conversation.id, "user", text, mode=mode)

    cache: ResponseCache | None = create_llm_cache(settings)  # summary + rewrite calls
    try:
        with trace(
            "chat turn",
            input={"mode": mode, "message": text},
            session_id=conversation.id,  # one Langfuse session per conversation
            metadata={"mode": mode},
        ) as root:
            memory = await build_memory(
                store, conversation.id, earlier, settings=settings, on_step=on_step, cache=cache
            )
            standalone, answer, payload = await _run_mode(
                mode,
                text,
                memory,
                settings=settings,
                client=client,
                on_step=on_step,
                cache=cache,
            )
            root.update(
                output={
                    "memory": {
                        "summary": memory.summary,
                        "recent_turns": len(memory.recent),
                        "known_papers": len(memory.papers),
                    },
                    "standalone": standalone,
                    "answer": answer[:500],
                }
            )
    except asyncio.CancelledError:  # the browser left: keep the question, mark it
        store.add_message(
            conversation.id, "assistant", INTERRUPTED, mode=mode, status="interrupted"
        )
        raise
    except Exception as exc:
        error = describe_llm_limit(exc) or f"{type(exc).__name__}: {exc}"
        store.add_message(
            conversation.id, "assistant", f"Failed: {error}", mode=mode, status="failed"
        )
        raise
    finally:
        if cache:
            cache.close()

    message: Message = store.add_message(
        conversation.id, "assistant", answer, mode=mode, standalone=standalone, result=payload
    )
    updated = store.get_conversation(user_id, conversation.id) or conversation
    return {
        "conversation": updated.model_dump(),
        "user_message": user_message.model_dump(),
        "message": message.model_dump(),
    }
