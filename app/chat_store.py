"""Chat sessions: each chat has a title, a message history and its own set of files.

Chats and messages are kept in a small SQLite database (data/chats.db).
A chat's files live in their own vector collection (see rag_pipeline.store_for).
"""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

from app.config import CHATS_DB

DEFAULT_TITLE = "New chat"


@contextmanager
def _conn():
    con = sqlite3.connect(CHATS_DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    with _conn() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                citations_json TEXT,
                mode TEXT,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
            """
        )


def create_chat(title: str = DEFAULT_TITLE) -> dict:
    now = time.time()
    chat = {"id": uuid.uuid4().hex[:12], "title": title, "created_at": now, "updated_at": now}
    with _conn() as con:
        con.execute(
            "INSERT INTO chats (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (chat["id"], chat["title"], now, now),
        )
    return chat


def list_chats(ids: list[str] | None = None) -> list[dict]:
    """All chats (or only the given ids), most recently used first."""
    with _conn() as con:
        if ids is None:
            rows = con.execute("SELECT * FROM chats ORDER BY updated_at DESC").fetchall()
        elif not ids:
            return []
        else:
            marks = ",".join("?" * len(ids))
            rows = con.execute(
                f"SELECT * FROM chats WHERE id IN ({marks}) ORDER BY updated_at DESC", list(ids)
            ).fetchall()
    return [dict(r) for r in rows]


def get_chat(chat_id: str) -> dict | None:
    with _conn() as con:
        row = con.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    return dict(row) if row else None


def rename_chat(chat_id: str, title: str) -> None:
    with _conn() as con:
        con.execute("UPDATE chats SET title = ? WHERE id = ?", (title.strip() or DEFAULT_TITLE, chat_id))


def touch(chat_id: str) -> None:
    """Mark a chat as just used (moves it to the top of the list)."""
    with _conn() as con:
        con.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (time.time(), chat_id))


def delete_chat(chat_id: str) -> None:
    with _conn() as con:
        con.execute("DELETE FROM chats WHERE id = ?", (chat_id,))


def add_message(chat_id: str, role: str, content: str, citations: list | None = None, mode: str | None = None):
    with _conn() as con:
        con.execute(
            "INSERT INTO messages (chat_id, role, content, citations_json, mode, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, role, content, json.dumps(citations) if citations is not None else None, mode, time.time()),
        )
    touch(chat_id)


def get_messages(chat_id: str) -> list[dict]:
    """Chat history in order: [{"role", "content", "citations", "mode"}]."""
    with _conn() as con:
        rows = con.execute(
            "SELECT role, content, citations_json, mode FROM messages WHERE chat_id = ? ORDER BY id", (chat_id,)
        ).fetchall()
    return [
        {
            "role": r["role"],
            "content": r["content"],
            "citations": json.loads(r["citations_json"]) if r["citations_json"] else [],
            "mode": r["mode"],
        }
        for r in rows
    ]


init_db()
