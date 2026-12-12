"""GET /api/models: what this install can do, so the UI can hide options that would fail.

SAM Audio (ukulele, acoustic/electric split) is the part that is often unavailable on the Mac. Its status
comes from config (backend) plus, for the `remote` backend, a quick GET <remote_url>/health (2 s timeout,
cached for 60 s). When SAM is off, the reason tells the user to separate on Colab and import the zip.
"""

from __future__ import annotations

import importlib.util
import platform
import time
from typing import Any

import httpx
from fastapi import APIRouter, Request

from ..config import AppConfig
from ..pipeline import PipelineOptions
from ..pipeline.run import GUITAR_ONLY_REASON, HQ_OFF_REASON
from .common import CHOICES, cfg_of, settings_of

router = APIRouter()
PROBE_TIMEOUT_S = 2.0
CACHE_S = 60.0
COLAB_HINT = "Separate with ukulele/split on Google Colab (notebooks/colab.ipynb) and import the result zip."


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _probe_remote(url: str, token: str) -> tuple[bool, str | None]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        resp = httpx.get(url.rstrip("/") + "/health", headers=headers, timeout=PROBE_TIMEOUT_S)
    except httpx.HTTPError as err:
        return False, f"The SAM GPU service at {url} is not reachable ({type(err).__name__}). {COLAB_HINT}"
    if resp.status_code != 200:
        return False, f"The SAM GPU service at {url} answered HTTP {resp.status_code}. {COLAB_HINT}"
    return True, None


def sam_status(cfg: AppConfig, fake: bool) -> dict[str, Any]:
    """{"backend", "available", "reason"} without loading anything."""
    if cfg.guitar_only:
        return {"backend": "none", "available": False, "reason": GUITAR_ONLY_REASON}
    if fake:
        return {"backend": "fake", "available": True, "reason": None}
    spec = cfg.model(cfg.pipeline.get("sam_model", "sam_base"))
    backend = str(spec.get("backend", "none")).lower()
    ok, reason = True, None
    if backend == "none":
        ok, reason = False, f"SAM Audio is off on this machine (backend = none). {COLAB_HINT}"
    elif backend == "torch":
        if not _has_module("sam_audio"):
            ok, reason = False, f"The sam_audio package is not installed (it needs a CUDA GPU). {COLAB_HINT}"
    elif backend == "mlx":
        if not _has_module("mlx_audio"):
            ok, reason = False, f"The mlx-audio package is not installed. {COLAB_HINT}"
        elif platform.system() != "Darwin" or platform.machine() != "arm64":
            ok, reason = False, f"The MLX backend needs an Apple Silicon Mac. {COLAB_HINT}"
    elif backend == "remote":
        ok, reason = _probe_remote(str(spec.get("remote_url", "")), str(spec.get("remote_token", "")))
    else:
        ok, reason = False, f"Unknown SAM backend {backend!r} in config.toml."
    return {"backend": backend, "available": ok, "reason": reason}


def cached_sam_status(request: Request) -> dict[str, Any]:
    state = request.app.state
    cached = getattr(state, "sam_status_cache", None)
    if cached and time.monotonic() - cached[0] < CACHE_S:
        return cached[1]
    status = sam_status(cfg_of(request), settings_of(request).fake)
    state.sam_status_cache = (time.monotonic(), status)
    return status


@router.get("/api/models")
def get_models(request: Request) -> dict[str, Any]:
    cfg, settings = cfg_of(request), settings_of(request)
    sam = cached_sam_status(request)
    missing: list[str] = []
    if not settings.fake:
        for name, spec in cfg.active_models.items():
            if spec.get("kind") == "msst" and not all(cfg.path(spec[k]).is_file() for k in ("config", "checkpoint")):
                missing.append(name)
    opts = PipelineOptions.from_config(cfg)
    defaults = {k: getattr(opts, k) for k in CHOICES}
    off = {"available": False, "reason": GUITAR_ONLY_REASON} if cfg.guitar_only else None
    na = {"available": False, "reason": sam["reason"]}
    return {
        "fake": settings.fake,
        "guitar_only": cfg.guitar_only,
        "options": {
            "guitar": {"available": True, "reason": None},
            "hq": off or ({"available": True, "reason": None} if opts.hq_model
                          else {"available": False, "reason": HQ_OFF_REASON}),
            "preclean": off or {"available": True, "reason": None},
            "ukulele": {"available": True, "reason": None} if sam["available"] else na,
            "split": {"available": True, "reason": None} if sam["available"] else na,
        },
        "defaults": defaults,
        "sam": sam,
        "missing_weights": sorted(missing),
        "limits": {"max_upload_mb": round(settings.max_upload_bytes / 2**20), "max_duration_s": settings.max_duration_s,
                   "max_import_mb": round(settings.max_import_bytes / 2**20), "ttl_hours": settings.ttl_hours},
    }
