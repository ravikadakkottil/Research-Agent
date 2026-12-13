"""
Chat memory: what a follow-up knows about its conversation, at a FIXED size however long
the conversation gets ("summary buffer memory").

    [running summary of the older turns, <= CHAT_SUMMARY_WORDS]   <- LLM-written, stored
    [the last CHAT_CONTEXT_TURNS turns as digests + their papers]  <- code, from the results
    [every paper the conversation's answers cited]                 <- data, never summarized

Why this shape (the token limit decides): on Groq's free tier one request may not exceed
8000 tokens, so the agent's whole request (system prompt, memory, all its tool results)
is budgeted at AGENT_MAX_INPUT_TOKENS (5000). Chat history can't be shortened later the
way tool results can (agent/history.py), so the memory must be small from the start:
~200 tokens of summary + ~450 per recent turn ~ 1100-1200 tokens, instead of everything.

Paper IDs never go through the summary: an LLM summary can garble "W2766453196", and a
wrong ID would show up as "unverified". The papers are kept as data instead: the agent
gets all of them as known papers (no prompt tokens), the LLM sees the recent ones' lines.

When a turn leaves the recent window, it is folded into the summary at the START of the
next message (one ~1-1.5k-token call). `summary_through` remembers the last folded answer,
so after a crash or a failed call the next message simply catches up. If the summary call
fails, the turn still runs with the previous summary (memory is never worth a failure).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable

from pydantic import BaseModel, Field

from research_agent.cache import ResponseCache
from research_agent.chat.context import Turn, all_turns, turn_for_llm, unique_papers
from research_agent.chat.store import ChatStore, Message
from research_agent.config import Settings
from research_agent.llm import ask_json, describe_llm_limit
from research_agent.models import Paper
from research_agent.prompts import CONVERSATION_SUMMARY_PROMPT

logger = logging.getLogger(__name__)

FOLD_BATCH = 3  # turns per summary call: keeps one call far below the request limit


class Memory(BaseModel):
    summary: str | None = None
    recent: list[Turn] = Field(default_factory=list)
    papers: list[Paper] = Field(default_factory=list)  # all turns' papers, each once

    @property
    def empty(self) -> bool:
        return not self.recent and not self.summary


class _Summary(BaseModel):
    summary: str = Field(min_length=1)


def _limit_words(text: str, words: int) -> str:
    """The prompt asks for <= words; a little over is fine, far over is cut."""
    parts = text.split()
    if len(parts) <= int(words * 1.3):
        return " ".join(parts)
    return " ".join(parts[:words]) + " …"


async def summarize(
    summary: str | None,
    turns: list[Turn],
    *,
    words: int,
    answer_chars: int,
    cache: ResponseCache | None = None,
) -> str:
    """The running summary with `turns` folded in."""
    payload = {
        "current_summary": summary,
        "older_turns": [
            {"question": t.question, "answer": turn_for_llm(t, answer_chars)} for t in turns
        ],
    }
    out = await ask_json(
        CONVERSATION_SUMMARY_PROMPT.format(words=words),
        json.dumps(payload, ensure_ascii=False),
        _Summary,
        cache=cache,
        reasoning_effort="low",  # a small, well-defined job (see llm.py)
    )
    return _limit_words(out.summary, words)


async def build_memory(
    store: ChatStore,
    conv_id: str,
    messages: list[Message],
    *,
    settings: Settings,
    on_step: Callable[[str], None] = lambda _: None,
    cache: ResponseCache | None = None,
) -> Memory:
    """The memory for the next message; folds turns that left the window into the summary."""
    turns = all_turns(messages)
    keep = max(settings.chat_context_turns, 0)
    recent = turns[-keep:] if keep else []
    older = turns[: len(turns) - len(recent)]
    papers = unique_papers(turns)
    if not settings.chat_summary_enabled:
        return Memory(recent=recent, papers=papers)

    summary, through = store.get_memory(conv_id)
    pending = [t for t in older if t.message_id > through]
    if pending:
        on_step(f"Updating the conversation summary with {len(pending)} older turn(s)...")
        try:
            for i in range(0, len(pending), FOLD_BATCH):
                batch = pending[i : i + FOLD_BATCH]
                summary = await summarize(
                    summary,
                    batch,
                    words=settings.chat_summary_words,
                    answer_chars=settings.chat_context_answer_chars,
                    cache=cache,
                )
                store.set_memory(conv_id, summary, batch[-1].message_id)  # progress kept
        except Exception as exc:  # noqa: BLE001 - memory must never fail the turn
            reason = describe_llm_limit(exc) or f"{type(exc).__name__}: {exc}"
            logger.warning("Conversation summary not updated: %s", reason)
            on_step(f"Couldn't update the conversation summary ({reason}); using the previous one.")
    return Memory(summary=summary, recent=recent, papers=papers)
