"""Shared helpers for the API routes: app state access, errors, and the job JSON the client sees."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException, Request

from ..config import AppConfig
from ..jobs.layout import JobPaths, valid_job_id
from ..jobs.store import Job, JobStore
from ..settings import Settings

# what a client may choose per job (PipelineOptions fields); everything else comes from config.toml
CHOICES = ("guitar", "ukulele", "split", "hq", "preclean")


def api_error(status: int, code: str, message: str) -> HTTPException:
    """Errors look like {"detail": {"code": "too_long", "message": "..."}} everywhere."""
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def settings_of(request: Request) -> Settings:
    return request.app.state.settings


def cfg_of(request: Request) -> AppConfig:
    return request.app.state.cfg


def store_of(request: Request) -> JobStore:
    return request.app.state.store


def paths_for(request: Request, job_id: str) -> JobPaths:
    return JobPaths.for_job(settings_of(request).jobs_dir, job_id)


def get_job(request: Request, job_id: str) -> Job:
    job = store_of(request).get(job_id) if valid_job_id(job_id) else None
    if job is None:
        raise api_error(404, "not_found", "No such song (it may have been deleted).")
    return job


def iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds") if ts else None


def slug(text: str) -> str:
    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", text or "")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_.") or "song"


def job_view(job: Job, settings: Settings) -> dict[str, Any]:
    base = f"/api/jobs/{job['id']}"
    view: dict[str, Any] = {
        "id": job["id"], "status": job["status"], "stage": job["stage"], "progress": round(job["progress"], 4),
        "error": job["error"], "cancel_requested": job["cancel_requested"], "source": job["source"],
        "filename": job["filename"],
        "duration_s": job["duration_s"], "options": job["options"],
        "created_at": iso(job["created_at"]), "started_at": iso(job["started_at"]),
        "finished_at": iso(job["finished_at"]),
        "expires_at": iso((job["finished_at"] or job["created_at"]) + settings.ttl_s) if settings.ttl_s > 0 else None,
        "events_url": f"{base}/events", "stems": [], "downloads": {},
    }
    result = job["result"]
    if job["status"] == "done" and result:
        for entry in result.get("stems", []):
            name = entry["name"]
            view["stems"].append({
                "name": name, "peak_abs": entry.get("peak_abs"), "clipped": entry.get("clipped", False),
                "wav_url": f"{base}/stems/{name}.wav",
                "mp3_url": f"{base}/stems/{name}.mp3" if entry.get("mp3") else None,
                "peaks_url": f"{base}/stems/{name}.peaks.json" if entry.get("peaks") else None,
            })
        view["downloads"] = {"wav": f"{base}/download.zip?format=wav"}
        if all(s["mp3_url"] for s in view["stems"]):
            view["downloads"]["mp3"] = f"{base}/download.zip?format=mp3"
        view["result"] = {k: result.get(k) for k in ("processed_s", "total_s", "rtf", "fake", "profile", "stages",
                                                      "partition_error")}
    return view
