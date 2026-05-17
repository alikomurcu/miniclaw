"""Session persistence backed by LangGraph's SqliteSaver, plus hygiene
helpers (metadata table, delete, prune).

LangGraph owns the `checkpoints` and `writes` tables. We own a separate
`session_meta` table — managed via PRAGMA user_version — that records
created/last-active timestamps so we can prune by age. Schema migrations
live in `_migrate`.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver


DEFAULT_DB = Path.home() / ".miniclaw" / "sessions.db"
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class SessionInfo:
    thread_id: str
    created_at: float
    last_active: float


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(db_path), check_same_thread=False)


def _migrate(conn: sqlite3.Connection) -> None:
    cur_version = conn.execute("PRAGMA user_version").fetchone()[0]
    if cur_version >= SCHEMA_VERSION:
        return
    if cur_version < 1:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS session_meta (
                thread_id   TEXT PRIMARY KEY,
                created_at  REAL NOT NULL,
                last_active REAL NOT NULL
            )
            """
        )
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def open_checkpointer(db_path: Path = DEFAULT_DB) -> SqliteSaver:
    conn = _connect(db_path)
    _migrate(conn)
    return SqliteSaver(conn)


def touch_session(thread_id: str, db_path: Path = DEFAULT_DB) -> None:
    """Record/refresh activity for a thread. Called on every chat turn."""
    now = time.time()
    conn = _connect(db_path)
    try:
        _migrate(conn)
        conn.execute(
            """
            INSERT INTO session_meta (thread_id, created_at, last_active)
            VALUES (?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET last_active = excluded.last_active
            """,
            (thread_id, now, now),
        )
        conn.commit()
    finally:
        conn.close()


def list_sessions(db_path: Path = DEFAULT_DB) -> list[str]:
    if not db_path.exists():
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id"
        ).fetchall()
        return [r[0] for r in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def list_session_infos(db_path: Path = DEFAULT_DB) -> list[SessionInfo]:
    """Sessions with timestamps, sorted by last_active desc. Threads that
    pre-date the metadata table appear with last_active=0."""
    if not db_path.exists():
        return []
    conn = _connect(db_path)
    try:
        _migrate(conn)
        rows = conn.execute(
            """
            SELECT c.thread_id,
                   COALESCE(m.created_at, 0),
                   COALESCE(m.last_active, 0)
            FROM (SELECT DISTINCT thread_id FROM checkpoints) c
            LEFT JOIN session_meta m USING (thread_id)
            ORDER BY COALESCE(m.last_active, 0) DESC, c.thread_id
            """
        ).fetchall()
        return [SessionInfo(tid, c, a) for tid, c, a in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def get_session_info(
    thread_id: str, db_path: Path = DEFAULT_DB
) -> SessionInfo | None:
    if not db_path.exists():
        return None
    conn = _connect(db_path)
    try:
        _migrate(conn)
        row = conn.execute(
            "SELECT created_at, last_active FROM session_meta WHERE thread_id = ?",
            (thread_id,),
        ).fetchone()
        if row is None:
            return None
        return SessionInfo(thread_id, row[0], row[1])
    finally:
        conn.close()


def delete_session(thread_id: str, db_path: Path = DEFAULT_DB) -> bool:
    """Drop one thread's checkpoints, writes, and metadata. Returns True if
    anything was removed."""
    if not db_path.exists():
        return False
    conn = _connect(db_path)
    try:
        _migrate(conn)
        cur = conn.execute(
            "DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,)
        )
        removed = cur.rowcount
        conn.execute("DELETE FROM writes WHERE thread_id = ?", (thread_id,))
        conn.execute("DELETE FROM session_meta WHERE thread_id = ?", (thread_id,))
        conn.commit()
        return removed > 0
    finally:
        conn.close()


def prune_sessions(
    older_than_days: float,
    db_path: Path = DEFAULT_DB,
) -> list[str]:
    """Delete sessions whose last_active is older than the cutoff. Sessions
    without metadata (pre-Tier-4) are NOT pruned to avoid data loss.
    Returns the list of removed thread_ids."""
    if not db_path.exists() or older_than_days <= 0:
        return []
    cutoff = time.time() - older_than_days * 86400
    conn = _connect(db_path)
    try:
        _migrate(conn)
        rows = conn.execute(
            "SELECT thread_id FROM session_meta WHERE last_active < ?",
            (cutoff,),
        ).fetchall()
    finally:
        conn.close()

    removed: list[str] = []
    for (tid,) in rows:
        if delete_session(tid, db_path):
            removed.append(tid)
    return removed


def vacuum(db_path: Path = DEFAULT_DB) -> None:
    if not db_path.exists():
        return
    conn = _connect(db_path)
    try:
        conn.execute("VACUUM")
        conn.commit()
    finally:
        conn.close()
