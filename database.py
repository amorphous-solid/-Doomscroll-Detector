"""SQLite persistence for study sessions and distraction events."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

DB_DIR = Path(__file__).resolve().parent / "data"
DB_PATH = DB_DIR / "doomscroll.db"


def _connect() -> sqlite3.Connection:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db() -> None:
    """Create database tables if they do not exist yet."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                duration_sec INTEGER NOT NULL DEFAULT 0,
                distractions INTEGER NOT NULL DEFAULT 0,
                focus_score REAL NOT NULL DEFAULT 100.0
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER,
                timestamp TEXT NOT NULL,
                message TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE SET NULL
            );
            """
        )


def calculate_focus_score(duration_sec: float, distractions: int) -> float:
    """Estimate focus score (0-100) from session length and distraction count.

    Each distraction deducts a gentle penalty scaled by how long you've studied
    so a single slip-up in a 1-hour session hurts less than in a 2-minute one.
    """
    if duration_sec <= 0 and distractions == 0:
        return 100.0
    minutes = max(duration_sec / 60.0, 1.0)
    penalty = distractions * max(4.0, min(15.0, 12.0 / (minutes ** 0.25)))
    return round(max(0.0, min(100.0, 100.0 - penalty)), 1)


def start_session() -> int:
    """Insert a new study session and return its ID."""
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO sessions (start_time, duration_sec, distractions, focus_score) "
            "VALUES (?, 0, 0, 100.0)",
            (now,),
        )
        return int(cur.lastrowid)


def update_session(
    session_id: int,
    duration_sec: int,
    distractions: int,
    focus_score: float | None = None,
) -> None:
    """Update live metrics for an ongoing session."""
    if focus_score is None:
        focus_score = calculate_focus_score(duration_sec, distractions)
    with _connect() as conn:
        conn.execute(
            "UPDATE sessions SET duration_sec = ?, distractions = ?, focus_score = ? "
            "WHERE id = ?",
            (int(duration_sec), int(distractions), float(focus_score), session_id),
        )


def end_session(
    session_id: int,
    duration_sec: int,
    distractions: int,
    focus_score: float | None = None,
) -> None:
    """Finalize a study session with its end timestamp and summary stats."""
    if focus_score is None:
        focus_score = calculate_focus_score(duration_sec, distractions)
    now = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        conn.execute(
            "UPDATE sessions SET end_time = ?, duration_sec = ?, distractions = ?, "
            "focus_score = ? WHERE id = ?",
            (now, int(duration_sec), int(distractions), float(focus_score), session_id),
        )


def log_event(session_id: int | None, message: str, confidence: float = 0.0) -> int:
    """Record a single probable phone-usage distraction event."""
    init_db()
    now = datetime.now().isoformat(timespec="seconds")
    with _connect() as conn:
        cur = conn.execute(
            "INSERT INTO events (session_id, timestamp, message, confidence) "
            "VALUES (?, ?, ?, ?)",
            (session_id, now, message, round(float(confidence), 3)),
        )
        return int(cur.lastrowid)


def get_recent_events(
    limit: int = 20, session_id: int | None = None
) -> list[dict[str, Any]]:
    """Fetch the most recent distraction events."""
    init_db()
    with _connect() as conn:
        if session_id is not None:
            rows = conn.execute(
                "SELECT id, session_id, timestamp, message, confidence "
                "FROM events WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, session_id, timestamp, message, confidence "
                "FROM events ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
    return [dict(r) for r in rows]


def get_recent_sessions(limit: int = 10) -> list[dict[str, Any]]:
    """Fetch the most recent study sessions."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, start_time, end_time, duration_sec, distractions, focus_score "
            "FROM sessions ORDER BY id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return [dict(r) for r in rows]


def get_totals() -> dict[str, Any]:
    """Return aggregate stats across all saved study sessions."""
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS sessions, "
            "COALESCE(SUM(duration_sec), 0) AS total_sec, "
            "COALESCE(SUM(distractions), 0) AS total_distractions "
            "FROM sessions"
        ).fetchone()
    return {
        "sessions": int(row["sessions"]),
        "total_sec": int(row["total_sec"]),
        "total_distractions": int(row["total_distractions"]),
    }
