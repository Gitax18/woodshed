"""Validate uploads with ffprobe: container/codec allowlist, duration and size limits."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

# ffprobe format_name values (comma-separated aliases) that we accept.
ALLOWED_FORMATS = {"mp3", "wav", "flac", "mov", "mp4", "m4a"}
# Audio codecs we accept: MP3, FLAC, AAC/ALAC (M4A) and PCM variants (WAV).
ALLOWED_CODECS = {"mp3", "flac", "aac", "alac"}


class AudioValidationError(ValueError):
    """Raised when an upload is not acceptable. `code` maps to an HTTP status in M1."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code  # too_large | unsupported | too_long | no_audio | corrupt


@dataclass(frozen=True)
class ProbeResult:
    format_name: str
    codec_name: str
    duration_s: float
    sample_rate: int
    channels: int
    size_bytes: int


def probe(path: str | os.PathLike[str]) -> ProbeResult:
    path = Path(path)
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", "-select_streams", "a", str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AudioValidationError("corrupt", f"ffprobe could not read the file: {proc.stderr.strip()[:300]}")
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        raise AudioValidationError("no_audio", "The file contains no audio stream.")
    stream, fmt = streams[0], info.get("format", {})
    duration = stream.get("duration") or fmt.get("duration")
    try:
        duration_s = float(duration)
    except (TypeError, ValueError):
        raise AudioValidationError("corrupt", "Could not determine the audio duration.") from None
    return ProbeResult(
        format_name=fmt.get("format_name", ""),
        codec_name=stream.get("codec_name", ""),
        duration_s=duration_s,
        sample_rate=int(stream.get("sample_rate") or 0),
        channels=int(stream.get("channels") or 0),
        size_bytes=path.stat().st_size,
    )


def validate(path: str | os.PathLike[str], *, max_duration_s: float, max_bytes: int) -> ProbeResult:
    size = Path(path).stat().st_size
    if size > max_bytes:
        raise AudioValidationError("too_large", f"File is {size / 1e6:.1f} MB; the limit is {max_bytes / 1e6:.0f} MB.")
    result = probe(path)
    formats = set(result.format_name.split(","))
    codec_ok = result.codec_name in ALLOWED_CODECS or result.codec_name.startswith("pcm_")
    if not formats & ALLOWED_FORMATS or not codec_ok:
        raise AudioValidationError(
            "unsupported",
            f"Unsupported audio ({result.format_name}/{result.codec_name}). Use MP3, WAV, FLAC or M4A.",
        )
    if result.duration_s > max_duration_s:
        raise AudioValidationError(
            "too_long", f"Audio is {result.duration_s / 60:.1f} min; the limit is {max_duration_s / 60:.0f} min."
        )
    if result.duration_s <= 0:
        raise AudioValidationError("no_audio", "The audio stream is empty.")
    return result
