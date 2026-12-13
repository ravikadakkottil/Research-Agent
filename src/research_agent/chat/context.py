"""
Follow-up questions: turning stored messages into what an LLM sees of the conversation.

The building blocks (memory.py puts them together):
  Turn        one earlier question + its successful answer, as a compact DIGEST made by
              code (no LLM): agent -> its answer; pipeline -> its summary paragraph;
              deep -> title, each section's key points, open problems. A deep report
              is thousands of words; its digest keeps what a follow-up refers back to.
  turn_for_llm   a digest shortened to CHAT_CONTEXT_ANSWER_CHARS + up to 8 of its papers
              ("title (year) [W123]")

How each mode uses the memory:
  agent     reads the conversation itself: a summary of older turns (system message),
            then the recent turns as real chat messages; ALL papers of the conversation
            are pre-loaded as known papers (they cost no prompt tokens), so a follow-up
            citing one of them verifies instead of being "unverified".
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

MAX_PAPERS_PER_TURN = 8  # paper lines an LLM sees per recent turn (~25 tokens each)
SECTION_TEXT_CHARS = 200  # a deep section without key points: the start of its text


class Turn(BaseModel):
    """One earlier question and its (successful) answer."""

    question: str
    mode: str | None
    answer: str  # the digest; shortened again when shown to an LLM
    papers: list[Paper] = Field(default_factory=list)  # what the answer cited / listed
    message_id: int = 0  # the assistant message: how far the summary has got


class StandaloneQuestion(BaseModel):
    question: str = Field(min_length=3)


def _deep_digest(r: DeepReport) -> str:
    lines = [r.title]
    for s in r.sections:
        points = "; ".join(s.key_points) or s.text.strip()[:SECTION_TEXT_CHARS]
        if points:
            lines.append(f"- {s.aspect or s.question}: {points}")
    if r.open_problems:
        lines.append("Open problems: " + "; ".join(r.open_problems))
    return "\n".join(lines)


def answer_and_papers(mode: str | None, result: dict[str, Any]) -> tuple[str, list[Paper]]:
    """The answer's digest and its papers, from a stored result of any mode."""
    if mode == "search":
        r = SearchResult.model_validate(result)
        return r.summary.answer, r.papers
    if mode == "deep":
        d = DeepReport.model_validate(result)
        return _deep_digest(d), d.sources
    a = AgentResult.model_validate(result)
    return a.answer, a.sources


def all_turns(messages: list[Message]) -> list[Turn]:
    """Every answered turn, oldest first. Failed or interrupted turns are left out."""
    turns: list[Turn] = []
    question: Message | None = None
    for m in messages:
        if m.role == "user":
            question = m
        elif question is not None and m.status == "ok" and m.result is not None:
            answer, papers = answer_and_papers(m.mode, m.result)
            turns.append(
                Turn(
                    question=question.content,
                    mode=m.mode,
                    answer=answer,
                    papers=papers,
                    message_id=m.id,
                )
            )
            question = None
    return turns


def build_context(messages: list[Message], *, max_turns: int) -> list[Turn]:
    """The last `max_turns` answered turns."""
    turns = all_turns(messages)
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
    """An earlier answer as an LLM sees it: the shortened digest, plus its papers."""
    text = _shorten(turn.answer, answer_chars)
    if papers := _paper_lines(turn.papers):
        text += f"\n\nPapers in this answer:\n{papers}"
    return text


def agent_history(
    turns: list[Turn], answer_chars: int, *, summary: str | None = None
) -> list[dict[str, str]]:
    """The memory as chat messages, inserted between the system prompt and the question."""
    history: list[dict[str, str]] = []
    if summary:
        history.append(
            {"role": "system", "content": f"Summary of the earlier conversation: {summary}"}
        )
    for t in turns:
        history.append({"role": "user", "content": t.question})
        history.append({"role": "assistant", "content": turn_for_llm(t, answer_chars)})
    return history


def unique_papers(turns: list[Turn]) -> list[Paper]:
    """Papers the answers cited, each once (first mention kept)."""
    seen: dict[str, Paper] = {}
    for t in turns:
        for p in t.papers:
            key = p.openalex_id or p.title or ""
            if key and key not in seen:
                seen[key] = p
    return list(seen.values())


def known_papers(turns: list[Turn]) -> list[Paper]:
    """Papers earlier answers cited: a follow-up may cite them again."""
    return unique_papers(turns)


async def rewrite_followup(
    message: str,
    turns: list[Turn],
    *,
    answer_chars: int,
    summary: str | None = None,
    cache: ResponseCache | None = None,
) -> str:
    """A standalone question for single-question modes. Nothing earlier: no LLM call."""
    if not turns and not summary:
        return message
    payload = {
        "summary_of_older_turns": summary,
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
        reasoning_effort="low",  # a small, well-defined job (see llm.py)
    )
    return " ".join(out.question.split())
