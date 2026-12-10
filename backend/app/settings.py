"""Runtime settings for the web app and worker: config.toml values plus a few environment variables.

    GI_DATA_DIR   where jobs live (default <repo>/data): data/jobs.sqlite3 and data/jobs/<id>/
    GI_FAKE=1     use weight-free stand-in models (run the whole app without downloads or a GPU)
    GI_CONFIG / GI_PROFILE   which config file / profile (see app/config.py)
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, AppConfig

MB = 1024 * 1024
TRUE = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    max_upload_bytes: int = 100 * MB
    max_duration_s: float = 600.0
    max_import_bytes: int = 2048 * MB
    ttl_hours: float = 24.0
    sweep_interval_s: float = 600.0
    progress_interval_s: float = 0.5   # worker: minimum time between progress writes
    poll_s: float = 0.5                # SSE: how often the job row is re-read
    ping_s: float = 15.0               # SSE: keep-alive comment interval
    worker_idle_s: float = 1.0         # worker: sleep when the queue is empty
    fake: bool = False
    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def db_path(self) -> Path:
        return self.data_dir / "jobs.sqlite3"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def ttl_s(self) -> float:
        return self.ttl_hours * 3600.0

    @classmethod
    def from_config(cls, cfg: AppConfig, **overrides: Any) -> Settings:
        audio, jobs, server = (cfg.raw.get(k, {}) for k in ("audio", "jobs", "server"))
        data_dir = os.environ.get("GI_DATA_DIR")
        settings = cls(
            data_dir=Path(data_dir).expanduser().resolve() if data_dir else REPO_ROOT / "data",
            max_upload_bytes=int(float(audio.get("max_upload_mb", 100)) * MB),
            max_duration_s=float(audio.get("max_duration_s", 600)),
            max_import_bytes=int(float(jobs.get("max_import_mb", 2048)) * MB),
            ttl_hours=float(jobs.get("ttl_hours", 24)),
            sweep_interval_s=float(jobs.get("sweep_interval_s", 600)),
            progress_interval_s=float(jobs.get("progress_interval_s", 0.5)),
            fake=os.environ.get("GI_FAKE", "").strip().lower() in TRUE,
            host=str(server.get("host", "127.0.0.1")),
            port=int(server.get("port", 8000)),
        )
        return replace(settings, **overrides)
