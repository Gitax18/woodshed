"""Stand-in chords for `--fake` mode and tests: a fixed progression with a spread of scores, no model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from .segments import build_segments

NAMES = ["N", "C:maj", "G:maj", "A:min", "F:maj7"]
FRAME_S = 0.1
STEP_S = 1.0
SCORES = (0.9, 0.85, 0.35, 0.5)   # per chord of the progression: two sure, two not


def analyze_fake(stem: Path) -> tuple[float, list[dict]]:
    duration = sf.info(stem).duration
    frames = int(np.ceil(duration / FRAME_S))
    turn = (np.arange(frames) * FRAME_S / STEP_S).astype(int) % len(SCORES)
    decoded = turn + 1
    scores = np.array(SCORES)[turn]
    posterior = np.tile(((1 - scores) / (len(NAMES) - 1))[:, None], (1, len(NAMES)))
    posterior[np.arange(frames), decoded] = scores
    triads = np.arange(len(NAMES))
    silent = np.zeros(frames, dtype=bool)
    return duration, build_segments(NAMES, triads, posterior, decoded, silent, FRAME_S, duration)
