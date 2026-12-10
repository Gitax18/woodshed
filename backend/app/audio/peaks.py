"""Waveform peaks for the player: wavesurfer.js renders these instead of decoding whole stems.

Format (version 1): {"version": 1, "sample_rate": 44100, "samples_per_peak": 441, "duration": 213.4,
"peaks": [[0.12, 0.31, ...]]}: one channel of max-abs values in [0, 1], 3 decimals, 100 per second
by default (about 21k numbers for a 3.5 min song). Pass `peaks` and `duration` to wavesurfer.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

PEAKS_VERSION = 1


def compute(audio: np.ndarray, sample_rate: int, per_second: int = 100) -> dict[str, Any]:
    """audio: (C, N) or (N,). Returns the peaks document."""
    x = np.abs(np.asarray(audio, dtype=np.float32))
    mono = x.max(axis=0) if x.ndim == 2 else x
    n = mono.shape[-1]
    spp = max(1, round(sample_rate / per_second))
    buckets = max(1, -(-n // spp))
    padded = np.zeros(buckets * spp, dtype=np.float32)
    padded[:n] = mono
    peaks = np.clip(padded.reshape(buckets, spp).max(axis=1), 0.0, 1.0)
    return {"version": PEAKS_VERSION, "sample_rate": int(sample_rate), "samples_per_peak": int(spp),
            "duration": round(n / sample_rate, 3), "peaks": [np.round(peaks, 3).tolist()]}


def write(path: str | os.PathLike[str], audio: np.ndarray, sample_rate: int, per_second: int = 100) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(compute(audio, sample_rate, per_second), separators=(",", ":")))
    return path
