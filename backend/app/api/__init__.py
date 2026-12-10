"""The web API (FastAPI). It only queues jobs and serves files; the worker process (app/worker.py) runs
the models, so this process never imports torch.

    uvicorn app.api:create_default_app --factory      # what `make api` / `gi serve` run
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from ..config import REPO_ROOT, AppConfig, load_config
from ..jobs.store import JobStore
from ..settings import Settings
from . import events, files, jobs, models
from .common import api_error

FORM_OVERHEAD = 1024 * 1024   # multipart boundaries and form fields around the file


class BodySizeLimit:
    """Reject uploads whose Content-Length is over the limit before reading them (413). Bodies without a
    Content-Length are still capped while they are copied to disk (api/jobs.py)."""

    def __init__(self, app: ASGIApp, limits: dict[str, int]):
        self.app = app
        self.limits = limits   # path -> max bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"] in self.limits:
            limit = self.limits[scope["path"]]
            length = dict(scope["headers"]).get(b"content-length")
            if length is not None and length.isdigit() and int(length) > limit + FORM_OVERHEAD:
                body = json.dumps({"detail": {"code": "too_large",
                                              "message": f"The file is larger than {limit // 2**20} MB."}}).encode()
                await send({"type": "http.response.start", "status": 413,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode()), (b"connection", b"close")]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    first = errors[0] if errors else {}
    where = ".".join(str(x) for x in first.get("loc", ()) if x not in ("body", "query", "path"))
    message = f"{where}: {first.get('msg', 'invalid request')}" if where else str(first.get("msg", "invalid request"))
    return JSONResponse(status_code=422, content={"detail": {"code": "bad_request", "message": message}})


def create_app(settings: Settings | None = None, cfg: AppConfig | None = None,
               frontend_dir: Path | None = None) -> FastAPI:
    cfg = cfg or load_config()
    settings = settings or Settings.from_config(cfg)
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(title="Guitar Isolator", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings = settings
    app.state.cfg = cfg
    app.state.store = JobStore(settings.db_path)
    app.add_exception_handler(RequestValidationError, validation_error)  # type: ignore[arg-type]
    app.add_middleware(BodySizeLimit, limits={"/api/jobs": settings.max_upload_bytes,
                                              "/api/jobs/import": settings.max_import_bytes})

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "fake": settings.fake}

    for module in (models, jobs, events, files):
        app.include_router(module.router)

    dist = frontend_dir if frontend_dir is not None else REPO_ROOT / "frontend" / "dist"
    if (dist / "index.html").is_file():
        add_frontend(app, dist)
    return app


def add_frontend(app: FastAPI, dist: Path) -> None:
    """Serve the built React app (`make frontend-build`; `make dev` uses Vite instead). Files are served as
    they are; any other non-API path gets index.html, so client-side routes like /jobs/<id> survive a reload."""
    root = dist.resolve()

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str) -> FileResponse:
        if path == "api" or path.startswith("api/"):
            raise api_error(404, "not_found", "No such API endpoint.")
        candidate = (root / path).resolve()
        if path and candidate.is_file() and candidate.is_relative_to(root):
            immutable = candidate.parent.name == "assets"     # Vite puts content-hashed files in assets/
            return FileResponse(candidate, headers={"Cache-Control": "public, max-age=31536000, immutable"
                                                    if immutable else "no-cache"})
        return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})


def create_default_app() -> FastAPI:
    return create_app()
