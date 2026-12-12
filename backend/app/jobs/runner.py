"""Separate one song and write its result folder (layout: app/jobs/layout.py, manifest: job.json).
Shared by `gi separate` and the worker."""

from __future__ import annotations

import json
import math
import secrets
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import peaks as peaks_mod
from ..audio.io import decode, encode_mp3, write_wav
from ..audio.probe import validate
from ..config import AppConfig
from ..pipeline import GUITAR, REST, run_pipeline
from ..profiling import PeakMemory, Timer
from ..separators import Registry

RESULT_FORMAT = "guitar-isolator-result"
RESULT_VERSION = 1
SEPARATION_SHARE = 0.9   # of the progress bar; the rest is writing/encoding the stems

Progress = Callable[[float, str], None]


class JobCancelled(Exception):
    """Raised from a progress callback to stop a job (the worker's cooperative cancel)."""


def _noop(_: float, __: str) -> None:
    pass


def process(song: Path, out_dir: Path, registry: Registry, cfg: AppConfig, *,
            progress: Progress | None = None, mp3: bool = True, zip_path: Path | None = None,
            max_seconds: float | None = None, env: dict[str, Any] | None = None, fake: bool = False,
            source_name: str | None = None) -> dict[str, Any]:
    """Validate, decode, separate, write stems + job.json (+ zip). Returns the manifest.

    Raises AudioValidationError for unacceptable input, and whatever the progress callback raises (JobCancelled).
    """
    report = progress or _noop
    limits = cfg.raw.get("audio", {})
    probed = validate(song, max_duration_s=math.inf if max_seconds else float(limits.get("max_duration_s", 600)),
                      max_bytes=int(float(limits.get("max_upload_mb", 100)) * 1024 * 1024))
    sr = cfg.sample_rate
    report(0.0, "decoding")
    mix = decode(song, sr, max_seconds=max_seconds)
    duration = mix.shape[1] / sr

    model = cfg.guitar_model
    report(0.0, "guitar")
    with PeakMemory() as mem, Timer() as timer:
        stems = run_pipeline(mix, registry.get(model), progress=lambda f: report(SEPARATION_SHARE * f, "guitar"))
    partition_error = float(np.abs(stems[GUITAR] + stems[REST] - mix).max())

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, (name, audio) in enumerate(stems.items()):
        report(SEPARATION_SHARE + (1 - SEPARATION_SHARE) * i / len(stems), "encoding")
        wav = write_wav(out_dir / f"{name}.wav", audio, sr, subtype="PCM_24")
        peak = float(np.abs(audio).max())
        entry: dict[str, Any] = {"name": name, "wav": wav.name, "peak_abs": round(peak, 4), "clipped": peak > 1.0}
        if mp3:
            entry["mp3"] = encode_mp3(wav, out_dir / f"{name}.mp3").name
        entry["peaks"] = peaks_mod.write(out_dir / f"{name}.peaks.json", audio, sr).name
        files.append(entry)

    manifest = {
        "format": RESULT_FORMAT, "version": RESULT_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {"file": source_name or song.name, "format": probed.format_name, "codec": probed.codec_name,
                   "duration_s": round(probed.duration_s, 2)},
        "processed_s": round(duration, 2), "sample_rate": sr, "fake": bool(fake), "stems": files,
        "stages": [{"name": GUITAR, "model": model, "seconds": round(timer.seconds, 2)}],
        "total_s": round(timer.seconds, 2), "rtf": round(timer.seconds / duration, 3) if duration else None,
        "memory": mem.report.to_dict(), "partition_error": partition_error,
        "environment": env or {},
    }
    (out_dir / "job.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if zip_path:
        write_zip(out_dir, zip_path, prefix=out_dir.name)
    report(1.0, "done")
    return manifest


def write_zip(folder: Path, zip_path: Path, prefix: str, names: list[str] | None = None) -> Path:
    """Zip `names` (default: every file) from `folder` under `prefix/`. Written to a temp name, then renamed,
    so a reader never sees half a zip. Audio is stored, not deflated (it doesn't compress)."""
    tmp = zip_path.with_name(f"{zip_path.name}.{secrets.token_hex(4)}.part")   # unique: two builders may race
    files = [folder / n for n in names] if names is not None else sorted(p for p in folder.iterdir() if p.is_file())
    try:
        with zipfile.ZipFile(tmp, "w") as zf:
            for f in files:
                kind = zipfile.ZIP_DEFLATED if f.suffix == ".json" else zipfile.ZIP_STORED
                zf.write(f, f"{prefix}/{f.name}", compress_type=kind)
        tmp.replace(zip_path)
    finally:
        tmp.unlink(missing_ok=True)
    return zip_path
