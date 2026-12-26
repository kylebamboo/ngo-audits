"""Zero-dependency SQLite persistence layer for reader Likes & Comments across workbench items.

Stores feedback locally in `data/artifacts/workbench_feedback.db` (WAL mode, never exported to HF).
Supports per-point likes (idempotent toggle per browser client_id) and plain-text comments with
strict input validation and size caps.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ARTIFACTS_DIR

DEFAULT_FEEDBACK_DB = ARTIFACTS_DIR / "workbench_feedback.db"

_TARGET_ID_RE = re.compile(r"^[A-Za-z0-9:._/@-]{2,140}$")
_CLIENT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _validate_target_id(target_id: str) -> str:
    tid = str(target_id or "").strip()
    if not _TARGET_ID_RE.fullmatch(tid):
        raise ValueError(f"Invalid feedback target_id: {tid!r}")
    return tid


def _validate_client_id(client_id: str | None) -> str:
    cid = str(client_id or "").strip()
    if not cid:
        return "anonymous"
    if not _CLIENT_ID_RE.fullmatch(cid):
        raise ValueError("Invalid client_id format.")
    return cid


def _clean_text(raw: str | None, *, max_len: int) -> str:
    s = _CTRL_CHARS_RE.sub("", str(raw or "")).strip()
    if len(s) > max_len:
        s = s[:max_len].strip()
    return s


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or DEFAULT_FEEDBACK_DB
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=5.0)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_likes (
            target_id TEXT NOT NULL,
            client_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (target_id, client_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feedback_comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_id TEXT NOT NULL,
            author TEXT NOT NULL,
            body TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_feedback_comments_target ON feedback_comments (target_id, id DESC)"
    )
    return conn


def get_feedback_summary(
    *,
    client_id: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return batch like/comment counts and liked state across all targets with activity."""
    cid = _validate_client_id(client_id)
    counts: dict[str, dict[str, Any]] = {}
    with _connect(db_path) as conn:
        for tid, cnt in conn.execute(
            "SELECT target_id, COUNT(*) FROM feedback_likes GROUP BY target_id"
        ).fetchall():
            counts[str(tid)] = {"likes": int(cnt), "comments": 0, "liked": False}
        if cid != "anonymous":
            for (tid,) in conn.execute(
                "SELECT target_id FROM feedback_likes WHERE client_id = ?", (cid,)
            ).fetchall():
                counts.setdefault(str(tid), {"likes": 0, "comments": 0, "liked": False})["liked"] = True
        for tid, cnt in conn.execute(
            "SELECT target_id, COUNT(*) FROM feedback_comments GROUP BY target_id"
        ).fetchall():
            counts.setdefault(str(tid), {"likes": 0, "comments": 0, "liked": False})["comments"] = int(cnt)
    return {"counts": counts}


def get_target_feedback(
    target_id: str,
    *,
    client_id: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return exact like count, liked state, and newest-first comments for one target_id."""
    tid = _validate_target_id(target_id)
    cid = _validate_client_id(client_id)
    lim = max(1, min(int(limit), 200))
    with _connect(db_path) as conn:
        likes = int(
            conn.execute("SELECT COUNT(*) FROM feedback_likes WHERE target_id = ?", (tid,)).fetchone()[0]
        )
        liked = False
        if cid != "anonymous":
            row = conn.execute(
                "SELECT 1 FROM feedback_likes WHERE target_id = ? AND client_id = ?", (tid, cid)
            ).fetchone()
            liked = row is not None
        rows = conn.execute(
            """
            SELECT id, author, body, created_at
            FROM feedback_comments
            WHERE target_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (tid, lim),
        ).fetchall()
    comments = [
        {"id": int(r[0]), "author": str(r[1]), "body": str(r[2]), "created_at": str(r[3])}
        for r in rows
    ]
    return {
        "target_id": tid,
        "likes": likes,
        "liked": liked,
        "comment_count": len(comments),
        "comments": comments,
    }


def toggle_like(
    target_id: str,
    *,
    client_id: str,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Idempotently toggle a like for `(target_id, client_id)` and return updated counts."""
    tid = _validate_target_id(target_id)
    cid = _validate_client_id(client_id)
    if cid == "anonymous":
        raise ValueError("client_id is required to like an item.")
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        exists = conn.execute(
            "SELECT 1 FROM feedback_likes WHERE target_id = ? AND client_id = ?", (tid, cid)
        ).fetchone()
        if exists:
            conn.execute(
                "DELETE FROM feedback_likes WHERE target_id = ? AND client_id = ?", (tid, cid)
            )
            liked = False
        else:
            conn.execute(
                "INSERT INTO feedback_likes (target_id, client_id, created_at) VALUES (?, ?, ?)",
                (tid, cid, now),
            )
            liked = True
        likes = int(
            conn.execute("SELECT COUNT(*) FROM feedback_likes WHERE target_id = ?", (tid,)).fetchone()[0]
        )
        comments = int(
            conn.execute("SELECT COUNT(*) FROM feedback_comments WHERE target_id = ?", (tid,)).fetchone()[0]
        )
        conn.commit()
    return {"target_id": tid, "likes": likes, "comments": comments, "liked": liked}


def add_comment(
    target_id: str,
    *,
    body: str,
    author: str | None = None,
    max_per_target: int = 250,
    max_global: int = 25000,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Append a validated plain-text reader comment for `target_id` with bounded storage caps."""
    tid = _validate_target_id(target_id)
    clean_body = _clean_text(body, max_len=1500)
    if len(clean_body) < 2:
        raise ValueError("Comment must be at least 2 characters long.")
    clean_author = _clean_text(author, max_len=60) or "Reader"
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        target_cnt = int(
            conn.execute("SELECT COUNT(*) FROM feedback_comments WHERE target_id = ?", (tid,)).fetchone()[0]
        )
        if target_cnt >= max_per_target:
            raise ValueError("Comment limit reached for this item.")
        global_cnt = int(conn.execute("SELECT COUNT(*) FROM feedback_comments").fetchone()[0])
        if global_cnt >= max_global:
            raise ValueError("Global comment capacity reached.")
        cur = conn.execute(
            "INSERT INTO feedback_comments (target_id, author, body, created_at) VALUES (?, ?, ?, ?)",
            (tid, clean_author, clean_body, now),
        )
        cid = int(cur.lastrowid or 0)
        likes = int(
            conn.execute("SELECT COUNT(*) FROM feedback_likes WHERE target_id = ?", (tid,)).fetchone()[0]
        )
        total_comments = int(
            conn.execute("SELECT COUNT(*) FROM feedback_comments WHERE target_id = ?", (tid,)).fetchone()[0]
        )
        conn.commit()
    return {
        "target_id": tid,
        "likes": likes,
        "comments": total_comments,
        "comment": {
            "id": cid,
            "author": clean_author,
            "body": clean_body,
            "created_at": now,
        },
    }
