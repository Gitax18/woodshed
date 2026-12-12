"""Chords of a finished job's guitar stem.

    GET  /api/jobs/{id}/chords     {status, available, error, result}
    POST /api/jobs/{id}/chords     ask the worker to find them (no-op if pending or already saved) -> the same

status: none | queued | running | done | error. `available` is false without the `chords` extra.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from .. import chords
from ..jobs.store import Job
from .common import api_error, paths_for, settings_of, store_of
from .files import done_job

router = APIRouter()


def view(request: Request, job: Job) -> dict[str, Any]:
    result = chords.load(paths_for(request, job["id"]).chords)
    pending = job["chords_status"]
    if pending in ("queued", "running"):
        status = pending
    elif result is not None:
        status = "done"
    else:
        status = "error" if pending == "error" else "none"
    return {"status": status, "available": chords.available(fake=settings_of(request).fake),
            "error": job["chords_error"] if status == "error" else None,
            "result": result if status == "done" else None}


@router.get("/api/jobs/{job_id}/chords")
def read_chords(request: Request, job_id: str) -> dict[str, Any]:
    return view(request, done_job(request, job_id))


@router.post("/api/jobs/{job_id}/chords")
def request_chords(request: Request, job_id: str) -> dict[str, Any]:
    job = done_job(request, job_id)
    if view(request, job)["status"] == "done":
        return view(request, job)
    if not chords.available(fake=settings_of(request).fake):
        raise api_error(409, "not_installed", "Chord finding is not installed. Run: uv sync --extra chords")
    return view(request, store_of(request).request_chords(job_id))  # type: ignore[arg-type]
