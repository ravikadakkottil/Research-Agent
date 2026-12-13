"""
Chat storage: users, conversations, messages, in one local SQLite file.

    users          id, email (unique, lowercase), created_at
    conversations  id (random hex), user_id, title, created_at, updated_at,
                   summary, summary_through   (chat memory, see memory.py)
    messages       id, conversation_id, role, mode, content, standalone, status,
                   result_json, created_at

Each assistant message keeps its full result (reading list / agent answer / deep report)
as JSON, so an old conversation re-renders without re-running anything (0 tokens), and
follow-up questions can use the papers earlier answers cited.

Every read or write of a conversation takes the user's id and checks ownership in SQL:
another user's conversation id simply isn't found.

Plain sqlite3, synchronous, like the caches: each call is a few milliseconds on a local
file. One connection guarded by a lock (FastAPI may call from several threads).
"""

from __future__ import annotations

import json
import re
import secrets
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

Role = Literal["user", "assistant"]
Mode = Literal["search", "agent", "deep"]
Status = Literal["ok", "failed", "interrupted"]

TITLE_CHARS = 60
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    summary TEXT,
    summary_through INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS conversations_by_user ON conversations(user_id, updated_at);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    mode TEXT,
    content TEXT NOT NULL,
    standalone TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    result_json TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
"""

# Columns added after the first release. CREATE TABLE IF NOT EXISTS doesn't touch an
# existing table, so an older chat.sqlite gets them with ALTER TABLE (a tiny migration).
_ADDED_COLUMNS = {
    "conversations": {
        "summary": "TEXT",
        "summary_through": "INTEGER NOT NULL DEFAULT 0",
    },
}


class User(BaseModel):
    id: int
    email: str


class Conversation(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class Message(BaseModel):
    id: int
    role: Role
    mode: Mode | None = None
    content: str  # the user's words, or the assistant's answer text / error
    standalone: str | None = None  # a follow-up rewritten as a standalone question
    status: Status = "ok"
    result: dict[str, Any] | None = None  # the full result JSON (assistant, status ok)
    created_at: str


def normalize_email(email: str) -> str:
    """Lowercase + trimmed; ValueError if it doesn't look like an email."""
    value = (email or "").strip().lower()
    if len(value) > 254 or not _EMAIL.match(value):
        raise ValueError("Enter a valid email address.")
    return value


def title_from(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= TITLE_CHARS else text[: TITLE_CHARS - 1].rstrip() + "…"


def _now() -> str:
    # Microseconds: two conversations touched in the same second must still sort right.
    return datetime.now(UTC).isoformat(timespec="microseconds")


class ChatStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        for table, columns in _ADDED_COLUMNS.items():
            existing = {row["name"] for row in self._db.execute(f"PRAGMA table_info({table})")}
            for name, definition in columns.items():
                if name not in existing:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")

    def close(self) -> None:
        self._db.close()

    def _query(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _write(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._db:  # `with db`: commit, or roll back on error
            return self._db.execute(sql, params)

    # --- users -------------------------------------------------------------------------

    def get_or_create_user(self, email: str) -> User:
        email = normalize_email(email)
        self._write(
            "INSERT OR IGNORE INTO users (email, created_at) VALUES (?, ?)", (email, _now())
        )
        (row,) = self._query("SELECT id, email FROM users WHERE email = ?", (email,))
        return User(id=row["id"], email=row["email"])

    def get_user(self, user_id: int) -> User | None:
        rows = self._query("SELECT id, email FROM users WHERE id = ?", (user_id,))
        return User(id=rows[0]["id"], email=rows[0]["email"]) if rows else None

    # --- conversations -------------------------------------------------------------------

    def create_conversation(self, user_id: int, title: str = "New chat") -> Conversation:
        now = _now()
        conv_id = secrets.token_hex(8)  # unguessable, not a counter
        title = title_from(title) or "New chat"
        self._write(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conv_id, user_id, title, now, now),
        )
        return Conversation(id=conv_id, title=title, created_at=now, updated_at=now)

    def list_conversations(self, user_id: int) -> list[Conversation]:
        rows = self._query(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE user_id = ? ORDER BY updated_at DESC, created_at DESC",
            (user_id,),
        )
        return [Conversation(**dict(r)) for r in rows]

    def get_conversation(self, user_id: int, conv_id: str) -> Conversation | None:
        rows = self._query(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE id = ? AND user_id = ?",
            (conv_id, user_id),
        )
        return Conversation(**dict(rows[0])) if rows else None

    def rename_conversation(self, user_id: int, conv_id: str, title: str) -> bool:
        cur = self._write(
            "UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
            (title_from(title), conv_id, user_id),
        )
        return cur.rowcount == 1

    def delete_conversation(self, user_id: int, conv_id: str) -> bool:
        cur = self._write(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, user_id)
        )
        return cur.rowcount == 1  # its messages go with it (ON DELETE CASCADE)

    # --- memory (running summary of older turns) -------------------------------------------

    def get_memory(self, conv_id: str) -> tuple[str | None, int]:
        """(summary, id of the last assistant message folded into it; 0 = none yet)."""
        rows = self._query(
            "SELECT summary, summary_through FROM conversations WHERE id = ?", (conv_id,)
        )
        return (rows[0]["summary"], rows[0]["summary_through"]) if rows else (None, 0)

    def set_memory(self, conv_id: str, summary: str, through: int) -> None:
        # Not updated_at: a summary isn't activity; the conversation shouldn't move up.
        self._write(
            "UPDATE conversations SET summary = ?, summary_through = ? WHERE id = ?",
            (summary, through, conv_id),
        )

    # --- messages ------------------------------------------------------------------------

    def add_message(
        self,
        conv_id: str,
        role: Role,
        content: str,
        *,
        mode: Mode | None = None,
        standalone: str | None = None,
        status: Status = "ok",
        result: dict[str, Any] | None = None,
    ) -> Message:
        now = _now()
        cur = self._write(
            "INSERT INTO messages (conversation_id, role, mode, content, standalone, status, "
            "result_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                conv_id,
                role,
                mode,
                content,
                standalone,
                status,
                json.dumps(result, ensure_ascii=False) if result is not None else None,
                now,
            ),
        )
        self._write("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
        return Message(
            id=cur.lastrowid,
            role=role,
            mode=mode,
            content=content,
            standalone=standalone,
            status=status,
            result=result,
            created_at=now,
        )

    def messages(self, conv_id: str) -> list[Message]:
        """All messages, oldest first. Call get_conversation() first: it checks the owner."""
        rows = self._query(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (conv_id,)
        )
        return [
            Message(
                id=r["id"],
                role=r["role"],
                mode=r["mode"],
                content=r["content"],
                standalone=r["standalone"],
                status=r["status"],
                result=json.loads(r["result_json"]) if r["result_json"] else None,
                created_at=r["created_at"],
            )
            for r in rows
        ]
