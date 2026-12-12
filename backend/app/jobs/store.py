"""The job queue: one SQLite table (app/db.py), shared by the API and the worker process.

Status flow:  queued -> running -> done | error | cancelled
The worker claims the oldest queued job with one atomic UPDATE ... RETURNING, so two workers can
never take the same job. Progress lives in the row; the API's SSE endpoint polls it.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..db import connect, migrate

Job = dict[str, Any]


def _row(row: sqlite3.Row | None) -> Job | None:
    if row is None:
        return None
    job = dict(row)
    job["result"] = json.loads(job["result"]) if job["result"] else None
    job["cancel_requested"] = bool(job["cancel_requested"])
    return job


class JobStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        with self._conn() as conn:
            migrate(conn)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    # -- create / read ------------------------------------------------------------------------
    def create(self, job_id: str, *, filename: str, duration_s: float | None = None, now: float | None = None) -> Job:
        now = time.time() if now is None else now
        with self._conn() as conn:
            # `options` and `source` are columns of schema v1 that nothing reads; NOT NULL, so fill them
            conn.execute(
                "INSERT INTO jobs (id, status, options, source, filename, duration_s, created_at) "
                "VALUES (?, 'queued', '{}', 'upload', ?, ?, ?)",
                (job_id, filename[:200], duration_s, now),
            )
        return self.get(job_id)  # type: ignore[return-value]

    def get(self, job_id: str) -> Job | None:
        with self._conn() as conn:
            return _row(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())

    def list_recent(self, limit: int = 50) -> list[Job]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [_row(r) for r in rows]  # type: ignore[misc]

    # -- worker side ----------------------------------------------------------------------------
    def claim_next(self, now: float | None = None) -> Job | None:
        """Atomically move the oldest queued job to running and return it (None if the queue is empty)."""
        now = time.time() if now is None else now
        with self._conn() as conn:
            row = conn.execute(
                "UPDATE jobs SET status = 'running', stage = 'starting', progress = 0, started_at = ?, "
                "attempts = attempts + 1, error = NULL "
                "WHERE id = (SELECT id FROM jobs WHERE status = 'queued' ORDER BY created_at, rowid LIMIT 1) "
                "AND status = 'queued' RETURNING *",
                (now,),
            ).fetchone()
        return _row(row)

    def set_progress(self, job_id: str, progress: float, stage: str) -> bool:
        """Record progress of a running job. Returns True if a cancel was requested."""
        with self._conn() as conn:
            row = conn.execute(
                "UPDATE jobs SET progress = ?, stage = ? WHERE id = ? AND status = 'running' "
                "RETURNING cancel_requested",
                (max(0.0, min(1.0, float(progress))), stage, job_id),
            ).fetchone()
        return bool(row and row[0])

    def finish(self, job_id: str, result: dict[str, Any], duration_s: float | None = None,
               now: float | None = None) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE jobs SET status = 'done', stage = 'done', progress = 1, finished_at = ?, result = ?, "
                "duration_s = COALESCE(?, duration_s) WHERE id = ?",
                (time.time() if now is None else now, json.dumps(result), duration_s, job_id),
            )

    def release(self, job_id: str) -> None:
        """Put a running job back in the queue without counting the attempt (worker shutting down)."""
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET status = 'queued', stage = '', progress = 0, started_at = NULL, "
                         "attempts = MAX(0, attempts - 1) WHERE id = ? AND status = 'running'", (job_id,))

    def fail(self, job_id: str, error: str, now: float | None = None) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET status = 'error', error = ?, finished_at = ? WHERE id = ?",
                         (error[:500], time.time() if now is None else now, job_id))

    def mark_cancelled(self, job_id: str, now: float | None = None) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET status = 'cancelled', stage = 'cancelled', finished_at = ? WHERE id = ?",
                         (time.time() if now is None else now, job_id))

    # -- chords (only for finished jobs; the job's own status stays 'done') ----------------------
    def request_chords(self, job_id: str) -> Job | None:
        """Queue chord finding for a done job, unless it is already queued or running."""
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET chords_status = 'queued', chords_error = NULL WHERE id = ? "
                         "AND status = 'done' AND (chords_status IS NULL OR chords_status = 'error')", (job_id,))
        return self.get(job_id)

    def claim_chords(self) -> Job | None:
        with self._conn() as conn:
            return _row(conn.execute(
                "UPDATE jobs SET chords_status = 'running' WHERE id = (SELECT id FROM jobs "
                "WHERE chords_status = 'queued' ORDER BY created_at, rowid LIMIT 1) "
                "AND chords_status = 'queued' RETURNING *").fetchone())

    def finish_chords(self, job_id: str, error: str | None = None) -> None:
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET chords_status = ?, chords_error = ? WHERE id = ?",
                         ("error" if error else None, error[:500] if error else None, job_id))

    # -- API side -------------------------------------------------------------------------------
    def request_cancel(self, job_id: str, now: float | None = None) -> Job | None:
        """Queued -> cancelled at once; running -> flag the worker; finished jobs are left alone."""
        now = time.time() if now is None else now
        with self._conn() as conn:
            conn.execute("UPDATE jobs SET status = 'cancelled', stage = 'cancelled', finished_at = ? "
                         "WHERE id = ? AND status = 'queued'", (now, job_id))
            conn.execute("UPDATE jobs SET cancel_requested = 1 WHERE id = ? AND status = 'running'", (job_id,))
        return self.get(job_id)

    def retry(self, job_id: str, now: float | None = None) -> Job | None:
        """Queue a failed or cancelled job again. Returns None if it is in any other state."""
        now = time.time() if now is None else now
        with self._conn() as conn:
            return _row(conn.execute(
                "UPDATE jobs SET status = 'queued', stage = '', progress = 0, error = NULL, attempts = 0, "
                "cancel_requested = 0, started_at = NULL, finished_at = NULL, created_at = ? "
                "WHERE id = ? AND status IN ('error', 'cancelled') RETURNING *", (now, job_id)).fetchone())

    def delete(self, job_id: str) -> str:
        """Delete a job that is not running. Returns 'deleted', 'running' or 'missing'."""
        with self._conn() as conn:
            row = conn.execute("DELETE FROM jobs WHERE id = ? AND status != 'running' RETURNING id",
                               (job_id,)).fetchone()
            if row:
                return "deleted"
            exists = conn.execute("SELECT 1 FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return "running" if exists else "missing"

    # -- maintenance ----------------------------------------------------------------------------
    def expired(self, ttl_s: float, now: float | None = None) -> list[str]:
        """Finished jobs older than the TTL, and queued jobs never picked up within it. Never running ones.
        A TTL of 0 keeps everything."""
        if ttl_s <= 0:
            return []
        cutoff = (time.time() if now is None else now) - ttl_s
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE (finished_at IS NOT NULL AND finished_at < ?) "
                "OR (status = 'queued' AND created_at < ?)", (cutoff, cutoff)).fetchall()
        return [r[0] for r in rows]

    def all_ids(self) -> set[str]:
        with self._conn() as conn:
            return {r[0] for r in conn.execute("SELECT id FROM jobs").fetchall()}

    def recover_on_startup(self, max_attempts: int = 2, now: float | None = None) -> tuple[list[str], list[str]]:
        """Jobs left 'running' by a worker that died: retry once, then give up."""
        now = time.time() if now is None else now
        with self._conn() as conn:
            requeued = [r[0] for r in conn.execute(
                "UPDATE jobs SET status = 'queued', stage = '', progress = 0, cancel_requested = 0 "
                "WHERE status = 'running' AND attempts < ? RETURNING id", (max_attempts,)).fetchall()]
            failed = [r[0] for r in conn.execute(
                "UPDATE jobs SET status = 'error', finished_at = ?, "
                "error = 'The worker stopped while running this job, twice. Try again.' "
                "WHERE status = 'running' RETURNING id", (now,)).fetchall()]
            # chords are not retried by themselves: the player offers to try again
            conn.execute("UPDATE jobs SET chords_status = 'error', chords_error = "
                         "'The worker stopped while finding chords. Try again.' WHERE chords_status = 'running'")
        return requeued, failed
