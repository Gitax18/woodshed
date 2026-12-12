"""Job routes: create, list, read, cancel, retry, delete.

    POST   /api/jobs              multipart: file                                              -> 201 job
    GET    /api/jobs              recent jobs, newest first
    GET    /api/jobs/{id}         one job (stem and download URLs once done)
    POST   /api/jobs/{id}/cancel  queued -> cancelled now; running -> stops at the next progress step
    POST   /api/jobs/{id}/retry   failed or cancelled -> queued again, using the file already uploaded
    DELETE /api/jobs/{id}         remove job and files (409 while running: cancel first)

Upload errors: 413 too_large, 415 unsupported, 422 too_long | no_audio | corrupt.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Annotated, Any, BinaryIO

from fastapi import APIRouter, File, Request, Response, UploadFile

from ..audio.probe import AudioValidationError, validate
from ..jobs.layout import input_suffix, new_job_id
from .common import api_error, get_job, job_view, paths_for, settings_of, store_of

router = APIRouter()
CHUNK = 1024 * 1024
STATUS_FOR_CODE = {"too_large": 413, "unsupported": 415, "too_long": 422, "no_audio": 422, "corrupt": 422}


def copy_limited(src: BinaryIO, dest: Path, max_bytes: int, what: str) -> int:
    """Copy an upload to disk, giving up (413) as soon as it exceeds max_bytes."""
    total = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as out:
        while chunk := src.read(CHUNK):
            total += len(chunk)
            if total > max_bytes:
                raise api_error(413, "too_large", f"{what} is larger than {max_bytes // 2**20} MB.")
            out.write(chunk)
    return total


@router.post("/api/jobs", status_code=201)
def create_job(request: Request, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    settings, store = settings_of(request), store_of(request)
    job_id = new_job_id()
    paths = paths_for(request, job_id)
    filename = Path(file.filename or "upload").name
    try:
        song = paths.input(input_suffix(filename))
        copy_limited(file.file, song, settings.max_upload_bytes, "The file")
        try:
            probed = validate(song, max_duration_s=settings.max_duration_s, max_bytes=settings.max_upload_bytes)
        except AudioValidationError as err:
            raise api_error(STATUS_FOR_CODE.get(err.code, 422), err.code, str(err)) from None
        job = store.create(job_id, filename=filename, duration_s=round(probed.duration_s, 2))
    except BaseException:
        shutil.rmtree(paths.root, ignore_errors=True)
        raise
    return job_view(job, settings)


@router.get("/api/jobs")
def list_jobs(request: Request, limit: int = 50) -> dict[str, Any]:
    settings = settings_of(request)
    jobs = store_of(request).list_recent(max(1, min(limit, 200)))
    return {"jobs": [job_view(j, settings) for j in jobs]}


@router.get("/api/jobs/{job_id}")
def read_job(request: Request, job_id: str) -> dict[str, Any]:
    return job_view(get_job(request, job_id), settings_of(request))


@router.post("/api/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    get_job(request, job_id)
    job = store_of(request).request_cancel(job_id)
    return job_view(job, settings_of(request))  # type: ignore[arg-type]


@router.post("/api/jobs/{job_id}/retry")
def retry_job(request: Request, job_id: str) -> dict[str, Any]:
    get_job(request, job_id)
    if paths_for(request, job_id).find_input() is None:
        raise api_error(409, "not_ready", "The uploaded file is gone: upload the song again.")
    job = store_of(request).retry(job_id)
    if job is None:
        raise api_error(409, "not_ready", "Only a failed or cancelled job can be tried again.")
    return job_view(job, settings_of(request))


@router.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(request: Request, job_id: str) -> Response:
    get_job(request, job_id)
    outcome = store_of(request).delete(job_id)
    if outcome == "running":
        raise api_error(409, "job_running", "The job is running: cancel it first, then delete it.")
    if outcome == "missing":
        raise api_error(404, "not_found", "No such job.")
    shutil.rmtree(paths_for(request, job_id).root, ignore_errors=True)
    return Response(status_code=204)
