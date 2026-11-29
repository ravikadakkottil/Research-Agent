"""
Follow-up questions: what a new message gets to know about the conversation.

The context is built from the STORED messages (the same rows the UI renders), for every
mode alike: the last CHAT_CONTEXT_TURNS question/answer pairs, each answer shortened to
CHAT_CONTEXT_ANSWER_CHARS, plus the papers it cited (ID, title, year).

How each mode uses it:
  agent     reads the conversation itself: the earlier turns become real chat messages
            in its history, and the papers they cited are pre-loaded as known papers,
            so a follow-up citing one of them verifies instead of being "unverified".
  pipeline  takes ONE question, so a follow-up ("what about its limitations?") is first
  deep      rewritten into a standalone question by one small LLM call (~1k tokens).
            The first message of a conversation skips that call.

Why our own messages table and not a LangGraph checkpointer: there are three different
graphs (a checkpointer would cover one), the UI needs the stored results anyway, and a
checkpointer would keep the whole state, tool results with abstracts included.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from research_agent.cache import ResponseCache
from research_agent.chat.store import Message
from research_agent.llm import ask_json
from research_agent.models import AgentResult, DeepReport, Paper, SearchResult
from research_agent.prompts import FOLLOWUP_REWRITE_PROMPT
from research_agent.sources.openalex import short_id

MAX_PAPERS_PER_TURN = 12


class Turn(BaseModel):
    """One earlier question and its (successful) answer."""

    question: str
    mode: str | None
    answer: str  # full text; shortened only when shown to an LLM
    papers: list[Paper] = Field(default_factory=list)  # what the answer cited / listed


class StandaloneQuestion(BaseModel):
    question: str = Field(min_length=3)


def answer_and_papers(mode: str | None, result: dict[str, Any]) -> tuple[str, list[Paper]]:
    """The answer text and its papers, from a stored result of any mode."""
    if mode == "search":
        r = SearchResult.model_validate(result)
        return r.summary.answer, r.papers
    if mode == "deep":
        r = DeepReport.model_validate(result)
        return r.to_markdown(), r.sources
    r = AgentResult.model_validate(result)
    return r.answer, r.sources


def build_context(messages: list[Message], *, max_turns: int) -> list[Turn]:
    """The last `max_turns` answered turns. Failed or interrupted turns are left out."""
    turns: list[Turn] = []
    question: Message | None = None
    for m in messages:
        if m.role == "user":
            question = m
        elif question is not None and m.status == "ok" and m.result is not None:
            answer, papers = answer_and_papers(m.mode, m.result)
            turns.append(Turn(question=question.content, mode=m.mode, answer=answer, papers=papers))
            question = None
    return turns[-max_turns:] if max_turns > 0 else []


def _shorten(text: str, chars: int) -> str:
    text = text.strip()
    return text if len(text) <= chars else text[:chars].rstrip() + " …"


def _paper_lines(papers: list[Paper]) -> str:
    lines = [
        f"- {p.title} ({p.year}) [{short_id(p.openalex_id)}]"
        for p in papers[:MAX_PAPERS_PER_TURN]
        if p.openalex_id
    ]
    return "\n".join(lines)


def turn_for_llm(turn: Turn, answer_chars: int) -> str:
    """An earlier answer as an LLM sees it: shortened, plus the papers it cited."""
    text = _shorten(turn.answer, answer_chars)
    if papers := _paper_lines(turn.papers):
        text += f"\n\nPapers in this answer:\n{papers}"
    return text


def agent_history(turns: list[Turn], answer_chars: int) -> list[dict[str, str]]:
    """Earlier turns as chat messages, inserted between the system prompt and the question."""
    history: list[dict[str, str]] = []
    for t in turns:
        history.append({"role": "user", "content": t.question})
        history.append({"role": "assistant", "content": turn_for_llm(t, answer_chars)})
    return history


def known_papers(turns: list[Turn]) -> list[Paper]:
    """Papers earlier answers cited: a follow-up may cite them again."""
    return [p for t in turns for p in t.papers]


async def rewrite_followup(
    message: str, turns: list[Turn], *, answer_chars: int, cache: ResponseCache | None = None
) -> str:
    """A standalone question for single-question modes. No earlier turns: no LLM call."""
    if not turns:
        return message
    payload = {
        "earlier_turns": [
            {"question": t.question, "answer": turn_for_llm(t, answer_chars)} for t in turns
        ],
        "new_message": message,
    }
    out = await ask_json(
        FOLLOWUP_REWRITE_PROMPT,
        json.dumps(payload, ensure_ascii=False),
        StandaloneQuestion,
        cache=cache,
    )
    return " ".join(out.question.split())
