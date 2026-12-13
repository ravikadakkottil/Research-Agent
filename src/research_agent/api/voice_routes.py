"""
Voice routes (login required: they use the account's Groq quota).

  POST /api/transcribe                     multipart: audio (the recorded clip),
                                           conversation_id (optional: hint words from it)
                                           -> {"text": "..."}  (goes into the input box)
  GET  /api/conversations/{id}/messages/{message_id}/speech
                                           -> what the 🔊 buttons read (voice/speakable.py)

Reading answers aloud uses the BROWSER's voice (speechSynthesis): no server audio, no
quota. This endpoint only prepares the text, so the cleaning rules are Python + tested.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from groq import APIStatusError

from research_agent.api.chat_routes import StoreDep, UserDep, _owned
from research_agent.chat.context import build_context
from research_agent.llm import describe_llm_limit
from research_agent.voice.speakable import Speech, speech_for
from research_agent.voice.transcribe import TranscriptionError, hint_from, transcribe

router = APIRouter(tags=["voice"])

HINT_TURNS = 3  # recent turns whose questions and paper titles become Whisper's hint


@router.post("/api/transcribe")
async def transcribe_audio(
    request: Request,
    user: UserDep,
    store: StoreDep,
    audio: Annotated[UploadFile, File(description="The recorded clip (webm/ogg/mp4/wav)")],
    conversation_id: Annotated[str | None, Form()] = None,
) -> dict[str, str]:
    settings = request.app.state.settings
    content_type = (audio.content_type or "").split(";")[0]
    if not content_type.startswith(("audio/", "video/")):  # Chrome may say video/webm
        raise HTTPException(status_code=415, detail="Send an audio recording.")
    limit = int(settings.stt_max_upload_mb * 1024 * 1024)
    data = await audio.read(limit + 1)  # never read more than the limit into memory
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="The recording is too long.")
    if not data:
        raise HTTPException(status_code=422, detail="The recording is empty.")

    hint = ""
    if conversation_id:
        _owned(store, user, conversation_id)  # 404 if it isn't this user's
        turns = build_context(store.messages(conversation_id), max_turns=HINT_TURNS)
        hint = hint_from(turns, settings.stt_hint_chars)
    try:
        text = await transcribe(
            data,
            filename=audio.filename or "question.webm",
            content_type=content_type,
            hint=hint,
            settings=settings,
        )
    except TranscriptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except APIStatusError as exc:
        if message := describe_llm_limit(exc):  # Whisper's own audio-seconds budget
            raise HTTPException(status_code=exc.status_code, detail=message) from exc
        raise HTTPException(
            status_code=502, detail="The speech-to-text service couldn't process the recording."
        ) from exc
    return {"text": text}


@router.get("/api/conversations/{conv_id}/messages/{message_id}/speech", response_model=Speech)
def message_speech(conv_id: str, message_id: int, user: UserDep, store: StoreDep) -> Speech:
    _owned(store, user, conv_id)
    message = next((m for m in store.messages(conv_id) if m.id == message_id), None)
    if message is None:
        raise HTTPException(status_code=404, detail="Message not found.")
    if message.role != "assistant" or message.status != "ok" or not message.result:
        raise HTTPException(status_code=409, detail="This message has no answer to read.")
    return speech_for(message.mode, message.result)
