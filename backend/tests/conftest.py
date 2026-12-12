from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from app.config import load_config

SR = 44100


@pytest.fixture(scope="session")
def cfg():
    """The config with the parked features on, so their code stays tested. test_guitar_only.py tests the default."""
    return load_config(profile="experimental")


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


# --- M1: web app fixtures ------------------------------------------------------------------------

@pytest.fixture(scope="session")
def song_mp3(tmp_path_factory) -> Path:
    """A 3 s stereo MP3 (shared, read-only)."""
    return ffmpeg_tone(tmp_path_factory.mktemp("songs") / "test song.mp3", 3.0, ["-c:a", "libmp3lame", "-b:a", "128k"])


@pytest.fixture
def settings(tmp_path, cfg):
    from app.settings import Settings

    return Settings.from_config(cfg, data_dir=tmp_path / "data", fake=True, progress_interval_s=0.0,
                                poll_s=0.02, ping_s=0.2, worker_idle_s=0.05)


@pytest.fixture
def client(settings, cfg):
    from app.api import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app(settings, cfg)) as c:
        yield c


@pytest.fixture
def worker(settings, cfg):
    from app.worker import Worker

    return Worker(settings, cfg, env={"test": True})
