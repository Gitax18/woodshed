"""Where a job's files live. One flat folder per job, the same layout `gi separate` writes:

    data/jobs/<id>/input.<ext>             the upload
    data/jobs/<id>/job.json                result manifest (app.jobs.runner, format guitar-isolator-result)
    data/jobs/<id>/<stem>.wav|.mp3         stems (24-bit WAV, 192 kbps MP3)
    data/jobs/<id>/<stem>.peaks.json       waveform peaks for the player
    data/jobs/<id>/download-<fmt>.zip      built on first download, then cached
    data/jobs/<id>/chords.json             chords of the guitar stem, once asked for (app.chords)
    data/jobs/<id>/worker.log              traceback when a job fails

Nothing here takes a path from the user: ids, stem names and formats are checked against allowlists.
"""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from ..pipeline import GUITAR, REST

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,32}$")
STEM_NAMES = frozenset({GUITAR, REST})
FORMATS = frozenset({"wav", "mp3"})
INPUT_SUFFIXES = frozenset({".mp3", ".wav", ".flac", ".m4a", ".mp4", ".aac"})
MANIFEST = "job.json"


def new_job_id() -> str:
    return secrets.token_urlsafe(9)  # 12 URL-safe characters


def valid_job_id(job_id: str) -> bool:
    return bool(JOB_ID_RE.match(job_id))


def input_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    return suffix if suffix in INPUT_SUFFIXES else ".audio"   # ffprobe reads the content, not the name


@dataclass(frozen=True)
class JobPaths:
    root: Path

    @classmethod
    def for_job(cls, jobs_dir: Path, job_id: str) -> JobPaths:
        if not valid_job_id(job_id):
            raise ValueError(f"invalid job id {job_id!r}")
        return cls(jobs_dir / job_id)

    def input(self, suffix: str) -> Path:
        return self.root / f"input{suffix}"

    def find_input(self) -> Path | None:
        return next(iter(sorted(self.root.glob("input.*"))), None)

    @property
    def manifest(self) -> Path:
        return self.root / MANIFEST

    @property
    def chords(self) -> Path:
        return self.root / "chords.json"

    @property
    def log(self) -> Path:
        return self.root / "worker.log"

    def stem(self, name: str, fmt: str) -> Path:
        if name not in STEM_NAMES or fmt not in FORMATS:
            raise ValueError(f"unknown stem {name!r} or format {fmt!r}")
        return self.root / f"{name}.{fmt}"

    def peaks(self, name: str) -> Path:
        if name not in STEM_NAMES:
            raise ValueError(f"unknown stem {name!r}")
        return self.root / f"{name}.peaks.json"

    def zip(self, fmt: str) -> Path:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}")
        return self.root / f"download-{fmt}.zip"
