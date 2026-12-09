"""Decode any supported file to stereo float32 with ffmpeg; write WAV stems."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf


def decode(path: str | os.PathLike[str], sample_rate: int = 44100, max_seconds: float | None = None) -> np.ndarray:
    """Return audio as a (2, N) float32 array at `sample_rate`. Mono sources are duplicated to 2 channels."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0"]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-ac", "2", "-ar", str(sample_rate), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode {path}: {proc.stderr.decode(errors='replace')[:300]}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).T
    return np.ascontiguousarray(audio, dtype=np.float32)


def write_wav(path: str | os.PathLike[str], audio: np.ndarray, sample_rate: int, subtype: str = "PCM_24") -> Path:
    """Write a (C, N) array. PCM output is clipped to [-1, 1] by libsndfile."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = audio.T if audio.ndim == 2 else audio
    sf.write(str(path), data, sample_rate, subtype=subtype)
    return path


def encode_mp3(src: str | os.PathLike[str], dest: str | os.PathLike[str], bitrate: str = "192k") -> Path:
    """Encode an audio file (e.g. a WAV stem) to MP3 with ffmpeg's libmp3lame."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-c:a", "libmp3lame", "-b:a", bitrate, str(dest)]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to encode {dest}: {proc.stderr.decode(errors='replace')[:300]}")
    return dest
