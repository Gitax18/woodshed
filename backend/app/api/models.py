"""GET /api/models: whether the model is installed, and the upload limits."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from .common import cfg_of, settings_of

router = APIRouter()


@router.get("/api/models")
def get_models(request: Request) -> dict[str, Any]:
    cfg, settings = cfg_of(request), settings_of(request)
    return {
        "fake": settings.fake,
        "missing_weights": [] if settings.fake else cfg.missing_weights(),
        "limits": {"max_upload_mb": round(settings.max_upload_bytes / 2**20), "max_duration_s": settings.max_duration_s,
                   "ttl_hours": settings.ttl_hours},
    }
