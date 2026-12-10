"""File routes for finished jobs.

    GET /api/jobs/{id}/stems/{stem}.wav | .mp3 | .peaks.json    (Range requests work: seeking in <audio>)
    GET /api/jobs/{id}/download.zip?format=wav|mp3              all stems + job.json; built once, then cached

Stem names and formats come from allowlists (app/jobs/layout.py) and must be listed in the job's result,
so no request path ever reaches the filesystem directly. The WAV zip is a valid import (POST /api/jobs/import).
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from ..jobs.layout import MANIFEST, STEM_NAMES
from ..jobs.runner import write_zip
from ..jobs.store import Job
from .common import api_error, get_job, paths_for, slug

router = APIRouter()
MEDIA = {"wav": "audio/wav", "mp3": "audio/mpeg", "peaks.json": "application/json"}


def done_job(request: Request, job_id: str) -> Job:
    job = get_job(request, job_id)
    if job["status"] != "done" or not job["result"]:
        raise api_error(409, "not_ready", f"The job is {job['status']}, not done.")
    return job


def stem_entry(job: Job, name: str) -> dict:
    for entry in job["result"].get("stems", []):
        if entry.get("name") == name:
            return entry
    raise api_error(404, "not_found", f"This job has no {name} stem.")


@router.get("/api/jobs/{job_id}/stems/{filename}")
def get_stem(request: Request, job_id: str, filename: str) -> FileResponse:
    job = done_job(request, job_id)
    kind = next((k for k in MEDIA if filename.endswith("." + k)), None)
    name = filename[: -len(kind) - 1] if kind else ""
    if kind is None or name not in STEM_NAMES:
        raise api_error(404, "not_found", "Unknown stem file.")
    entry = stem_entry(job, name)
    key = "peaks" if kind == "peaks.json" else kind
    if not entry.get(key):
        raise api_error(404, "not_found", f"No {kind} file for the {name} stem.")
    paths = paths_for(request, job_id)
    path = paths.peaks(name) if kind == "peaks.json" else paths.stem(name, kind)
    if not path.is_file():
        raise api_error(404, "not_found", "The file is gone (the job may have expired).")
    return FileResponse(path, media_type=MEDIA[kind], filename=f"{slug(job['filename'])}_{name}.{kind}",
                        content_disposition_type="inline")


@router.get("/api/jobs/{job_id}/download.zip")
def download_zip(request: Request, job_id: str, format: str = "wav") -> FileResponse:  # noqa: A002
    job = done_job(request, job_id)
    if format not in ("wav", "mp3"):
        raise api_error(422, "bad_format", "format must be wav or mp3.")
    entries = job["result"].get("stems", [])
    if not all(e.get(format) for e in entries):
        raise api_error(404, "not_found", f"This job has no {format} files.")
    paths = paths_for(request, job_id)
    zip_path = paths.zip(format)
    name = slug(job["filename"])
    if not zip_path.is_file():
        names = [MANIFEST] + [paths.stem(e["name"], format).name for e in entries]
        names += [paths.peaks(e["name"]).name for e in entries if e.get("peaks")]
        write_zip(paths.root, zip_path, prefix=name, names=names)
    return FileResponse(zip_path, media_type="application/zip", filename=f"{name}-stems-{format}.zip")
