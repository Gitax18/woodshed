"""SQLite for the job queue: one table, WAL mode, schema versioned with PRAGMA user_version.

Every caller opens its own short-lived connection (cheap for SQLite) so the API's threads and the
worker process never share one. See DECISIONS D1 and D22.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

STATUSES = ("queued", "running", "done", "error", "cancelled")

MIGRATIONS: list[str] = [
    # v1
    f"""
    CREATE TABLE jobs (
        id               TEXT PRIMARY KEY,
        status           TEXT NOT NULL CHECK (status IN ({", ".join(repr(s) for s in STATUSES)})),
        stage            TEXT NOT NULL DEFAULT '',
        progress         REAL NOT NULL DEFAULT 0,
        error            TEXT,
        options          TEXT NOT NULL,          -- unused since the app became guitar only
        source           TEXT NOT NULL CHECK (source IN ('upload', 'import')),
        filename         TEXT NOT NULL,          -- original file name, for display only
        duration_s       REAL,
        attempts         INTEGER NOT NULL DEFAULT 0,
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        created_at       REAL NOT NULL,          -- unix seconds
        started_at       REAL,
        finished_at      REAL,
        result           TEXT                    -- JSON: job.json
    );
    CREATE INDEX jobs_queue ON jobs (status, created_at);
    """,
    # v2: chords of a finished job are a second, small piece of work (DECISIONS D49). NULL = nothing pending;
    # the result itself is the file chords.json in the job folder.
    """
    ALTER TABLE jobs ADD COLUMN chords_status TEXT CHECK (chords_status IN ('queued', 'running', 'error'));
    ALTER TABLE jobs ADD COLUMN chords_error TEXT;
    """,
]


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)  # autocommit; explicit BEGIN where needed
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations atomically; safe if the API and the worker start at the same time."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        for i, script in enumerate(MIGRATIONS[version:], start=version + 1):
            for statement in (s.strip() for s in script.split(";")):
                if statement:
                    conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {i}")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return len(MIGRATIONS)
