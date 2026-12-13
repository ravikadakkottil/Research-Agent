"""
Helpers shared by the research routes (app.py) and the chat routes (chat_routes.py):
per-request settings, error -> HTTP status, and Server-Sent-Event streaming.

SSE (Server-Sent Events) = one long HTTP response where the server writes small text
messages:
    event: step
    data: "1) Asking LLM for a search plan..."
Browsers read it with the built-in EventSource API. No extra libraries.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from research_agent.api.schemas import ErrorBody
from research_agent.config import Settings
from research_agent.deep import DeepResearchError
from research_agent.llm import EmptyAnswerError, LLMOutputError, describe_llm_limit
from research_agent.sources.openalex import OpenAlexClient, OpenAlexRateLimitError

logger = logging.getLogger(__name__)
StepCallback = Callable[[str], None]

ERRORS: dict[int | str, dict[str, Any]] = {
    413: {"model": ErrorBody, "description": "Question needs more LLM context than allowed"},
    429: {"model": ErrorBody, "description": "OpenAlex or LLM rate limit reached"},
    502: {"model": ErrorBody, "description": "LLM returned an unexpected format"},
}


def request_settings(request: Request, use_cache: bool) -> tuple[Settings, OpenAlexClient | None]:
    """
    Settings + client for one request.

    use_cache=False -> settings copy with caching off, and no shared client
    (the pipeline then creates a temporary uncached one).
    """
    settings: Settings = request.app.state.settings
    if use_cache:
        return settings, request.app.state.openalex
    return settings.model_copy(update={"cache_enabled": False}), None


def to_http_error(exc: Exception) -> HTTPException:
    """Translate our domain errors into HTTP status codes."""
    if isinstance(exc, OpenAlexRateLimitError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, LLMOutputError):
        return HTTPException(status_code=502, detail="The LLM returned an unexpected format.")
    if message := describe_llm_limit(exc):
        # 429 = try again later; 413 = this question needs too much, narrow it down
        status = 429 if getattr(exc, "status_code", None) == 429 else 413
        return HTTPException(status_code=status, detail=message)
    if isinstance(exc, DeepResearchError | EmptyAnswerError):  # the message says why
        return HTTPException(status_code=502, detail=str(exc))
    logger.exception("Unhandled error", exc_info=exc)
    return HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


def sse(event: str, data: Any) -> str:
    """Format one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_run(run: Callable[[StepCallback], Awaitable[Any]]) -> AsyncIterator[str]:
    """
    Run a job in the background and stream its progress as SSE.

        job --on_step--> asyncio.Queue --> this generator --> HTTP response

    The queue decouples the job (producer) from the HTTP response (consumer).
    If the browser disconnects, the `finally` cancels the job so it stops
    using LLM / OpenAlex budget for nobody.
    """
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def worker() -> None:
        try:
            result = await run(lambda msg: queue.put_nowait(("step", msg)))
            await queue.put(("result", result))
        except Exception as exc:  # noqa: BLE001 - every failure becomes an error event
            http_error = to_http_error(exc)
            await queue.put(
                ("failure", {"status": http_error.status_code, "detail": http_error.detail})
            )
        finally:
            await queue.put(("done", None))

    task = asyncio.create_task(worker())
    try:
        while True:
            event, data = await queue.get()
            if event == "done":
                break
            yield sse(event, data)
    finally:
        task.cancel()


def sse_response(generator: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # don't buffer
    )
