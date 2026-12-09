"""Stateless SAM Audio HTTP service. Runs on a CUDA GPU (Modal, RunPod, any box).

    POST /separate?description=ukulele&reranking_candidates=1&predict_spans=false   (npz body, see
         app/separators/remote.py for the wire format)
    GET  /health

Environment for `create_default_app`:
    SAM_MODEL_ID       default facebook/sam-audio-base (gated: the box needs HF access / HF_TOKEN)
    SAM_DEVICE         default cuda
    GPU_SERVICE_TOKEN  if set, requests must send `Authorization: Bearer <token>`
"""

from __future__ import annotations

import hmac
import os
import threading
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response

from app.separators.remote import NPZ_MEDIA_TYPE, pack_npz, unpack_npz
from app.separators.sam_backends import SamBackend, TorchSamBackend

MAX_BODY_BYTES = 64 * 1024 * 1024   # ~5.8 min of mono 48 kHz float32
MAX_WINDOW_SECONDS = 120.0          # the client sends 10-30 s windows; refuse anything silly
MAX_RERANK = 16


def create_app(backend: SamBackend, token: str | None = None) -> FastAPI:
    app = FastAPI(title="SAM Audio separation service")
    lock = threading.Lock()  # one GPU job at a time

    def check_auth(authorization: str | None = Header(default=None)) -> None:
        if not token:
            return
        expected = f"Bearer {token}"
        if not authorization or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="missing or wrong bearer token")

    @app.get("/health", dependencies=[Depends(check_auth)])
    def health() -> dict[str, Any]:
        return {"status": "ok", "sample_rate": backend.sample_rate, "model": backend.info()}

    @app.post("/separate", dependencies=[Depends(check_auth)])
    async def separate(
        request: Request,
        description: str = Query(..., min_length=1, max_length=200),
        reranking_candidates: int = Query(1, ge=1, le=MAX_RERANK),
        predict_spans: bool = Query(False),
    ) -> Response:
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="audio window too large")
        try:
            payload = unpack_npz(body)
            audio = np.asarray(payload["audio"], dtype=np.float32).reshape(-1)
            sample_rate = int(payload.get("sample_rate", backend.sample_rate))
        except Exception as err:  # noqa: BLE001 - any malformed body is a client error
            raise HTTPException(status_code=400, detail=f"body must be an npz with 'audio': {err}") from None
        if sample_rate != backend.sample_rate:
            raise HTTPException(status_code=422, detail=f"audio must be {backend.sample_rate} Hz mono")
        if audio.size == 0 or audio.size / sample_rate > MAX_WINDOW_SECONDS:
            raise HTTPException(status_code=422, detail=f"window must be 0-{MAX_WINDOW_SECONDS:.0f} s")
        if not np.all(np.isfinite(audio)):
            raise HTTPException(status_code=422, detail="audio contains NaN/inf")

        def run() -> tuple[np.ndarray, np.ndarray]:
            with lock:
                return backend.separate(audio, description, reranking_candidates=reranking_candidates,
                                        predict_spans=predict_spans)

        from starlette.concurrency import run_in_threadpool

        target, residual = await run_in_threadpool(run)
        data = pack_npz(target=np.asarray(target, dtype=np.float32), residual=np.asarray(residual, dtype=np.float32),
                        sample_rate=np.int32(backend.sample_rate))
        return Response(content=data, media_type=NPZ_MEDIA_TYPE)

    return app


def create_default_app() -> FastAPI:
    backend = TorchSamBackend(os.environ.get("SAM_MODEL_ID", "facebook/sam-audio-base"),
                              device=os.environ.get("SAM_DEVICE", "cuda"))
    backend.load()  # load at startup so the first request doesn't time out
    return create_app(backend, token=os.environ.get("GPU_SERVICE_TOKEN") or None)
