"""
Answers as text that sounds right when read aloud (by the browser's voice, or later a
TTS model). Made by code, no LLM: 0 tokens, and the same answer always reads the same.

What changes compared with the screen:
  [W2766453196]        removed (the citations stay on screen; spoken IDs are noise)
  $x^2$, \\( ... \\)     "(formula)"
  a table              one sentence per row: "first cell: other cells; ..." (header
                       row skipped). Agent answers often put their main content in tables
  code blocks          left out
  # Heading            "Heading." (a pause, instead of being run into the next sentence)
  **bold**, [text](url)  just the text

Per mode:
  search  the summary paragraph + "The reading list has 12 papers, starting with ..."
  agent   the answer
  deep    `summary`: title, introduction, each section's key points, open problems
          (a full report would take 5-10 minutes); `sections`: each section in full,
          for the per-section play buttons
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from research_agent.models import AgentResult, DeepReport, SearchResult

READING_LIST_TITLES = 3  # titles named after a pipeline summary

_CODE_BLOCK = re.compile(r"```.*?```", re.S)
_MATH = re.compile(r"\$\$.+?\$\$|\\\[.+?\\\]|\\\(.+?\\\)|\$[^$\n]+?\$", re.S)
# [W123] and [W1, W2; W3], with an optional "(" ... ")" or leading space around them
_IDS = r"\[(?:W\d+(?:\s*[,;]\s*)?)+\]"
_CITATION = re.compile(rf"\s*(?:\(\s*{_IDS}\s*\)|{_IDS})")  # "( ... )" only as a pair
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_TABLE_SEPARATOR = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*\|?\s*$")  # |---|:--:|
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*(.+?)\s*#*\s*$", re.M)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+", re.M)
_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", re.M)
_EMPHASIS = re.compile(r"(\*\*|\*|~~)(?=\S)(.+?)(?<=\S)\1|\b(__|_)(?=\S)(.+?)(?<=\S)\3\b")
_INLINE_CODE = re.compile(r"`([^`]*)`")
_BLOCKQUOTE = re.compile(r"^\s*>\s?", re.M)


class SpokenSection(BaseModel):
    index: int
    label: str
    text: str


class Speech(BaseModel):
    """What the 🔊 buttons read: `summary` for the answer, `sections` for deep reports."""

    summary: list[str]  # read one after another
    sections: list[SpokenSection] = Field(default_factory=list)


def _sentence(line: str) -> str:
    """A line as a sentence: ends with punctuation, so the voice pauses after it."""
    line = line.strip()
    return line if not line or line[-1] in ".!?:;…" else line + "."


def _row(line: str) -> str:
    cells = [c.strip().rstrip(".;") for c in line.strip().strip("|").split("|")]
    cells = [c for c in cells if c]
    if len(cells) < 2:
        return cells[0] if cells else ""
    return f"{cells[0]}: " + "; ".join(cells[1:])


def _tables(text: str) -> str:
    """Each Markdown table -> one line per body row (the header row is skipped)."""
    out: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith("|"):
            out.append(lines[i])
            i += 1
            continue
        block = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i])
            i += 1
        has_header = len(block) > 1 and _TABLE_SEPARATOR.match(block[1])
        out.extend(_row(line) for line in (block[2:] if has_header else block))
    return "\n".join(out)


def speakable(markdown: str) -> str:
    """Markdown (with citations and math) -> plain text for a voice."""
    text = _CODE_BLOCK.sub(" ", markdown)
    text = _MATH.sub(" (formula) ", text)
    text = _CITATION.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _tables(text)
    text = _RULE.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _HEADING.sub(lambda m: _sentence(m.group(1)), text)
    text = _BULLET.sub("", text)
    text = _INLINE_CODE.sub(r"\1", text)
    for _ in range(2):  # nested emphasis: ***x*** / **_x_**
        text = _EMPHASIS.sub(lambda m: m.group(2) or m.group(4), text)
    lines = [_sentence(line) for line in text.splitlines()]  # bullets/headings pause
    text = " ".join(line for line in lines if line)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)  # "word ." after a removed citation
    text = re.sub(r"\.{2,}", ".", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _search(r: SearchResult) -> Speech:
    parts = [speakable(r.summary.answer)]
    if r.papers:
        named = [
            f"{p.title} ({p.year})" if p.year else (p.title or "")
            for p in r.papers[:READING_LIST_TITLES]
        ]
        parts.append(
            f"The reading list has {len(r.papers)} papers, starting with: "
            + "; ".join(n for n in named if n)
            + "."
        )
    return Speech(summary=parts)


def _deep(r: DeepReport) -> Speech:
    summary = [_sentence(r.title)]
    if r.introduction:
        summary.append(speakable(r.introduction))
    sections: list[SpokenSection] = []
    for s in r.sections:
        label = s.aspect or s.question
        if s.key_points:
            summary.append(
                f"Section {s.index + 1}, {_sentence(label)} "
                + " ".join(_sentence(speakable(p)) for p in s.key_points)
            )
        if s.text:
            sections.append(
                SpokenSection(
                    index=s.index,
                    label=label,
                    text=f"Section {s.index + 1}, {_sentence(label)} {speakable(s.text)}",
                )
            )
    if r.open_problems:
        summary.append(
            "Open problems: " + " ".join(_sentence(speakable(p)) for p in r.open_problems)
        )
    return Speech(summary=summary, sections=sections)


def speech_for(mode: str | None, result: dict[str, Any]) -> Speech:
    """The spoken version of a stored result of any mode."""
    if mode == "search":
        return _search(SearchResult.model_validate(result))
    if mode == "deep":
        return _deep(DeepReport.model_validate(result))
    return Speech(summary=[speakable(AgentResult.model_validate(result).answer)])
