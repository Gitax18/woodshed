from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.config import load_config

SR = 44100


@pytest.fixture(scope="session")
def cfg():
    return load_config()


def make_mix(seconds: float = 6.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    """Stereo test signal with low, mid and high content plus a little noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    left = 0.3 * np.sin(2 * np.pi * 196 * t) + 0.2 * np.sin(2 * np.pi * 1500 * t) + 0.1 * np.sin(2 * np.pi * 7000 * t)
    right = 0.25 * np.sin(2 * np.pi * 330 * t) + 0.15 * np.sin(2 * np.pi * 2500 * t)
    mix = np.stack([left, right]) + 0.01 * rng.standard_normal((2, t.size))
    return mix.astype(np.float32)


@pytest.fixture
def mix() -> np.ndarray:
    return make_mix()


def ffmpeg_tone(path: Path, seconds: float, codec_args: list[str], channels: int = 2) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
           f"sine=frequency=440:sample_rate=48000:duration={seconds}", "-ac", str(channels), *codec_args, str(path)]
    subprocess.run(cmd, check=True)
    return path
