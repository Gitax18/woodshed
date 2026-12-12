"""Job routes: create (upload or Colab import), list, read, cancel, delete.

    POST   /api/jobs              multipart: file + guitar/ukulele/split/hq/preclean (true/false) -> 201 job
    POST   /api/jobs/import       multipart: file = a `gi separate --zip` result zip            -> 201 job (done)
    GET    /api/jobs              recent jobs, newest first
    GET    /api/jobs/{id}         one job (stem and download URLs once done)
    POST   /api/jobs/{id}/cancel  queued -> cancelled now; running -> stops at the next progress step
    POST   /api/jobs/{id}/retry   failed or cancelled -> queued again, using the file already uploaded
    DELETE /api/jobs/{id}         remove job and files (409 while running: cancel first)

Upload errors: 413 too_large, 415 unsupported, 422 too_long | no_audio | corrupt | bad_options | sam_unavailable.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any, BinaryIO

from fastapi import APIRouter, File, Form, Request, Response, UploadFile

from ..audio.probe import AudioValidationError, validate
from ..jobs.importer import ResultImportError, import_result
from ..jobs.layout import input_suffix, new_job_id
from ..pipeline import PipelineOptions
from .common import CHOICES, api_error, cfg_of, get_job, job_view, paths_for, settings_of, store_of
from .models import cached_sam_status

router = APIRouter()
CHUNK = 1024 * 1024
OptBool = Annotated[bool | None, Form()]   # None: use the config.toml default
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
def create_job(request: Request, file: Annotated[UploadFile, File()], guitar: OptBool = None,
               ukulele: OptBool = None, split: OptBool = None, hq: OptBool = None,
               preclean: OptBool = None) -> dict[str, Any]:
    settings, cfg, store = settings_of(request), cfg_of(request), store_of(request)
    given = {"guitar": guitar, "ukulele": ukulele, "split": split, "hq": hq, "preclean": preclean}
    opts = PipelineOptions.from_config(cfg, **given)
    try:
        opts.validate()
    except ValueError as err:
        raise api_error(422, "bad_options", str(err)) from None
    options = {k: getattr(opts, k) for k in CHOICES}
    if opts.ukulele or opts.split:
        sam = cached_sam_status(request)
        if not sam["available"]:
            raise api_error(422, "sam_unavailable", sam["reason"] or "SAM Audio is not available.")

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
        job = store.create(job_id, options=options, source="upload", filename=filename,
                           duration_s=round(probed.duration_s, 2))
    except BaseException:
        shutil.rmtree(paths.root, ignore_errors=True)
        raise
    return job_view(job, settings)


@router.post("/api/jobs/import", status_code=201)
def import_job(request: Request, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
    settings, cfg, store = settings_of(request), cfg_of(request), store_of(request)
    job_id = new_job_id()
    paths = paths_for(request, job_id)
    tmp_dir = settings.data_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as tmp:
        zip_path = Path(tmp) / "result.zip"
        copy_limited(file.file, zip_path, settings.max_import_bytes, "The zip")
        try:
            manifest = import_result(zip_path, paths.root, max_bytes=settings.max_import_bytes,
                                     sample_rate=cfg.sample_rate)
        except ResultImportError as err:
            raise api_error(413 if err.code == "too_large" else 422, err.code, err.message) from None
    try:
        source = manifest.get("source") or {}
        job = store.create(job_id, options={k: (manifest.get("options") or {}).get(k) for k in CHOICES},
                           source="import", filename=str(source.get("file") or file.filename or "import")[:200],
                           status="done", duration_s=source.get("duration_s"), result=manifest)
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
