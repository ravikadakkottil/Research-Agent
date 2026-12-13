"""
Speech-to-text for spoken questions: Groq Whisper (whisper-large-v3-turbo).

    browser records a clip (MediaRecorder, Opus) -> POST /api/transcribe -> Whisper -> text
    -> the text goes INTO the input box; the user checks it and presses Send

Never sent automatically: a misheard term ("GNN" -> "GN N") would waste a whole research
run, and the user can fix it in a second.

The hint ("prompt"): Whisper accepts a short text of words it should expect (~224 tokens).
In a conversation we pass its recent questions and the titles of the papers it cited, so
follow-ups like "compare it with Veličković's GAT paper" are spelled right.

Limits: Whisper has its own free-tier budget (audio seconds, separate from the LLM's
tokens): 20 requests/min, 28,800 audio seconds/day. The audio itself is never stored or
traced; the trace gets the clip's size and the resulting text.
"""

from __future__ import annotations

from research_agent.chat.context import Turn
from research_agent.config import Settings
from research_agent.llm import get_client
from research_agent.tracing import observe

BASE_HINT = "A question about research papers and scientific topics."


def hint_from(turns: list[Turn], max_chars: int) -> str:
    """Words Whisper should expect: recent questions first, then cited paper titles."""
    parts = [BASE_HINT]
    for t in reversed(turns):  # the most recent turns are the most useful
        parts.append(t.question)
    for t in reversed(turns):
        parts.extend(p.title for p in t.papers if p.title)
    hint, seen = "", set()
    for part in parts:
        part = " ".join(part.split())
        if not part or part.lower() in seen:
            continue
        candidate = f"{hint} {part}".strip() if hint else part
        if len(candidate) > max_chars:
            break
        hint = candidate
        seen.add(part.lower())
    return hint


class TranscriptionError(RuntimeError):
    """Whisper heard nothing usable (silence, noise, a too-short clip)."""


async def transcribe(
    audio: bytes,
    *,
    filename: str,
    content_type: str,
    hint: str,
    settings: Settings,
) -> str:
    """The text of one recorded clip."""
    with observe(
        "speech to text",
        as_type="generation",
        model=settings.stt_model,
        input={"bytes": len(audio), "type": content_type, "hint": hint},
    ) as obs:
        result = await get_client().audio.transcriptions.create(
            model=settings.stt_model,
            file=(filename, audio, content_type),
            language=settings.stt_language,
            prompt=hint or None,
            response_format="json",
            temperature=0.0,  # the most likely words, not creative ones
        )
        text = " ".join((getattr(result, "text", "") or "").split())
        obs.update(output=text)
    if not text:
        raise TranscriptionError("No speech was recognised. Try again, a little closer.")
    return text
