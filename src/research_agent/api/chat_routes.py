"""
Chat routes: email login, conversations, and one streaming endpoint per chat turn.

  POST   /auth/login                   {email} -> user (sets the session cookie)
  GET    /auth/me                      the logged-in user, or 401
  POST   /auth/logout                  clears the session
  GET    /api/conversations            the user's conversations, newest first
  POST   /api/conversations            {title?} -> a new, empty conversation
  GET    /api/conversations/{id}       the conversation + all its messages (with results)
  PATCH  /api/conversations/{id}       {title} -> renamed
  DELETE /api/conversations/{id}       deleted, messages too
  GET    /api/conversations/{id}/stream?mode=&question=
         run one turn (follow-ups use the conversation), stream progress, save it

Login is email only: it IDENTIFIES the user, it doesn't authenticate them. Anyone who
types an email sees that email's history. Fine on your own machine (127.0.0.1); add a
magic link or password before anyone else can reach the server.

Another user's conversation id answers 404, not 403: it doesn't reveal that it exists.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from research_agent.api.streaming import StepCallback, request_settings, sse_response, stream_run
from research_agent.chat.runner import run_turn
from research_agent.chat.store import ChatStore, Conversation, Message, Mode, User

router = APIRouter()


class LoginRequest(BaseModel):
    email: str = Field(max_length=254)


class NewConversation(BaseModel):
    title: str = Field(default="New chat", max_length=200)


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class ConversationDetail(BaseModel):
    conversation: Conversation
    messages: list[Message]


# --- dependencies -------------------------------------------------------------------------


def get_store(request: Request) -> ChatStore:
    return request.app.state.chat_store


# Annotated dependencies: "a ChatStore, provided by get_store()". FastAPI calls get_store
# per request; the route just declares `store: StoreDep`.
StoreDep = Annotated[ChatStore, Depends(get_store)]


def current_user(request: Request, store: StoreDep) -> User:
    """The logged-in user (session cookie), or 401. Every chat route depends on it."""
    user_id = request.session.get("user_id")
    user = store.get_user(user_id) if isinstance(user_id, int) else None
    if user is None:
        raise HTTPException(status_code=401, detail="Not logged in.")
    return user


UserDep = Annotated[User, Depends(current_user)]


def _owned(store: ChatStore, user: User, conv_id: str) -> Conversation:
    conversation = store.get_conversation(user.id, conv_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return conversation


# --- auth ---------------------------------------------------------------------------------


@router.post("/auth/login", response_model=User, tags=["chat"])
def login(body: LoginRequest, request: Request, store: StoreDep) -> User:
    try:
        user = store.get_or_create_user(body.email)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    request.session.clear()  # a new login never inherits an old session's data
    request.session["user_id"] = user.id
    return user


@router.get("/auth/me", response_model=User, tags=["chat"])
def me(user: UserDep) -> User:
    return user


@router.post("/auth/logout", tags=["chat"])
def logout(request: Request) -> dict[str, bool]:
    request.session.clear()
    return {"ok": True}


# --- conversations ------------------------------------------------------------------------


@router.get("/api/conversations", response_model=list[Conversation], tags=["chat"])
def list_conversations(user: UserDep, store: StoreDep) -> list[Conversation]:
    return store.list_conversations(user.id)


@router.post("/api/conversations", response_model=Conversation, tags=["chat"])
def create_conversation(
    user: UserDep,
    store: StoreDep,
    body: NewConversation | None = None,
) -> Conversation:
    return store.create_conversation(user.id, (body or NewConversation()).title)


@router.get("/api/conversations/{conv_id}", response_model=ConversationDetail, tags=["chat"])
def get_conversation(conv_id: str, user: UserDep, store: StoreDep) -> ConversationDetail:
    conversation = _owned(store, user, conv_id)
    return ConversationDetail(conversation=conversation, messages=store.messages(conv_id))


@router.patch("/api/conversations/{conv_id}", response_model=Conversation, tags=["chat"])
def rename_conversation(
    conv_id: str,
    body: Rename,
    user: UserDep,
    store: StoreDep,
) -> Conversation:
    _owned(store, user, conv_id)
    store.rename_conversation(user.id, conv_id, body.title)
    return _owned(store, user, conv_id)


@router.delete("/api/conversations/{conv_id}", tags=["chat"])
def delete_conversation(conv_id: str, user: UserDep, store: StoreDep) -> dict[str, bool]:
    if not store.delete_conversation(user.id, conv_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"ok": True}


@router.get("/api/conversations/{conv_id}/stream", tags=["chat", "streaming"])
def chat_stream(
    conv_id: str,
    request: Request,
    user: UserDep,
    store: StoreDep,
    question: Annotated[str, Query(min_length=3, max_length=500)],
    mode: Mode = "search",
    use_cache: bool = True,
) -> StreamingResponse:
    """One chat turn with live progress. Events: `step`, `result` (saved messages), `failure`."""
    conversation = _owned(store, user, conv_id)
    settings, client = request_settings(request, use_cache)

    async def run(on_step: StepCallback) -> dict[str, Any]:
        return await run_turn(
            store,
            user.id,
            conversation,
            mode,
            question.strip(),
            settings=settings,
            client=client,
            on_step=on_step,
        )

    return sse_response(stream_run(run))
