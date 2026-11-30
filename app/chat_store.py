"""Chat sessions: each chat has a title, a message history and its own set of files.

Storage:
  - DATABASE_URL set (postgresql://...)  -> Postgres, e.g. a free Neon / Supabase database.
    Use this on hosts with a temporary disk (Render free tier), so chats survive restarts.
  - otherwise                             -> SQLite file data/chats.db (local use).

A chat's files live in the vector store (see rag_pipeline.store_for).
"""
import json
import secrets
import threading
import time
import uuid
from contextlib import contextmanager

from app import config

DEFAULT_TITLE = "New chat"
IS_POSTGRES = config.DATABASE_URL.startswith(("postgres://", "postgresql://"))

_pool = None
_pool_lock = threading.Lock()


def _get_pool():
    """One shared Postgres connection pool (opening a new TLS connection per query is slow)."""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                from psycopg.rows import dict_row
                from psycopg_pool import ConnectionPool

                _pool = ConnectionPool(
                    config.DATABASE_URL,
                    min_size=1,
                    max_size=5,
                    kwargs={"row_factory": dict_row, "autocommit": False},
                    check=ConnectionPool.check_connection,  # hosted DBs drop idle connections
                    open=True,
                )
    return _pool


class _Conn:
    """Tiny wrapper so the same SQL (with ? placeholders) runs on SQLite and Postgres."""

    def __init__(self, con):
        self.con = con

    def execute(self, sql: str, params: tuple | list = ()):
        if IS_POSTGRES:
            sql = sql.replace("?", "%s")
        return self.con.execute(sql, params)


@contextmanager
def _conn():
    if IS_POSTGRES:
        with _get_pool().connection() as con:  # commits on success, rolls back on error
            yield _Conn(con)
        return
    import sqlite3

    con = sqlite3.connect(config.CHATS_DB)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield _Conn(con)
        con.commit()
    finally:
        con.close()


def init_db() -> None:
    id_col = "BIGSERIAL PRIMARY KEY" if IS_POSTGRES else "INTEGER PRIMARY KEY AUTOINCREMENT"
    real = "DOUBLE PRECISION" if IS_POSTGRES else "REAL"
    statements = [
        f"""CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at {real} NOT NULL,
            updated_at {real} NOT NULL
        )""",
        f"""CREATE TABLE IF NOT EXISTS messages (
            id {id_col},
            chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            citations_json TEXT,
            mode TEXT,
            created_at {real} NOT NULL
        )""",
        "CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id)",
        "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        # How long each file took to upload (browser -> server) and to index (shown next to the file name).
        f"""CREATE TABLE IF NOT EXISTS file_stats (
            chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
            source TEXT NOT NULL,
            index_seconds {real} NOT NULL,
            upload_seconds {real},
            processing_seconds {real},
            PRIMARY KEY (chat_id, source)
        )""",
    ]
    with _conn() as con:
        for sql in statements:
            con.execute(sql)
    # Databases created by an earlier version lack this column.
    _add_column_if_missing("file_stats", "upload_seconds", real)
    _add_column_if_missing("file_stats", "processing_seconds", real)


def _add_column_if_missing(table: str, column: str, col_type: str) -> None:
    with _conn() as con:
        if IS_POSTGRES:
            con.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {col_type}")
        elif column not in {r["name"] for r in con.execute(f"PRAGMA table_info({table})").fetchall()}:
            con.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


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


def set_file_times(chat_id: str, source: str, index_seconds: float, upload_seconds: float | None = None) -> None:
    """Times for a freshly indexed file. processing_seconds is filled in later by the web UI."""
    with _conn() as con:
        con.execute(
            "INSERT INTO file_stats (chat_id, source, index_seconds, upload_seconds, processing_seconds) "
            "VALUES (?, ?, ?, ?, NULL) "
            "ON CONFLICT (chat_id, source) DO UPDATE SET index_seconds = excluded.index_seconds, "
            "upload_seconds = excluded.upload_seconds, processing_seconds = NULL",
            (chat_id, source, index_seconds, upload_seconds),
        )


def set_processing_time(chat_id: str, source: str, processing_seconds: float) -> None:
    """Full server time for a file: indexing plus saving it and refreshing the page."""
    with _conn() as con:
        con.execute(
            "UPDATE file_stats SET processing_seconds = ? WHERE chat_id = ? AND source = ?",
            (processing_seconds, chat_id, source),
        )


def get_file_times(chat_id: str) -> dict[str, dict]:
    """{file name: {"upload", "index", "processing"}} in seconds (None when unknown) for one chat."""
    with _conn() as con:
        rows = con.execute(
            "SELECT source, index_seconds, upload_seconds, processing_seconds FROM file_stats WHERE chat_id = ?",
            (chat_id,),
        ).fetchall()
    return {
        r["source"]: {"upload": r["upload_seconds"], "index": r["index_seconds"], "processing": r["processing_seconds"]}
        for r in rows
    }


def delete_file_times(chat_id: str, source: str) -> None:
    with _conn() as con:
        con.execute("DELETE FROM file_stats WHERE chat_id = ? AND source = ?", (chat_id, source))


def browser_secret() -> str:
    """Key that encrypts each browser's saved chat list. It must stay the same across restarts,
    so it is kept in the database (BROWSER_SECRET env var overrides it)."""
    if config.BROWSER_SECRET:
        return config.BROWSER_SECRET
    with _conn() as con:
        row = con.execute("SELECT value FROM settings WHERE key = 'browser_secret'").fetchone()
        if row:
            return row["value"]
        # Keep the key from older versions (stored in a file) so existing browsers keep their chats.
        legacy = config.DATA_DIR / ".browser_secret"
        value = legacy.read_text().strip() if legacy.exists() else secrets.token_hex(16)
        # ON CONFLICT: if another worker saved a key at the same moment, use theirs.
        con.execute("INSERT INTO settings (key, value) VALUES ('browser_secret', ?) ON CONFLICT (key) DO NOTHING", (value,))
        return con.execute("SELECT value FROM settings WHERE key = 'browser_secret'").fetchone()["value"]


init_db()
