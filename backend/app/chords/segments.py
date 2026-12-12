"""Frame-by-frame chord probabilities -> the segments the player shows, each with how sure the model is.

The scores are the model's own averaged probabilities. They are not calibrated against labelled guitar
recordings, so they rank chords ("this one is shakier than that one") and are not a chance of being right.
"""

from __future__ import annotations

from typing import Any

import numpy as np

HIGH_SCORE = 0.6     # the exact label: show it as it is
HIGH_TRIAD = 0.6     # root + major/minor/sus/dim/aug is this likely, whatever the extension: "medium"
MIN_SILENCE_S = 1.0  # shorter gaps are rests between strums, and keep their chord
SILENCE_BELOW_LOUD_DB = 35.0
SILENCE_FLOOR_DB = -55.0


def silent_frames(mono: np.ndarray, sr: int, hop: int, n_frames: int, window: int = 4096) -> np.ndarray:
    """Which frames hold no guitar worth naming. A separated stem is near-silent where the song has no guitar,
    and the model would still name a chord there."""
    power = np.concatenate([[0.0], np.cumsum(np.square(mono, dtype=np.float64))])
    centres = np.arange(n_frames) * hop
    lo = np.clip(centres - window // 2, 0, mono.size)
    hi = np.clip(centres + window // 2, 0, mono.size)
    rms = np.sqrt((power[hi] - power[lo]) / np.maximum(hi - lo, 1))
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    threshold = max(SILENCE_FLOOR_DB, float(np.percentile(db, 95)) - SILENCE_BELOW_LOUD_DB)
    quiet = db < threshold
    for start, end in runs(quiet):
        if quiet[start] and (end - start) * hop / sr < MIN_SILENCE_S:
            quiet[start:end] = False
    return quiet


def runs(values: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every run of equal values."""
    if values.size == 0:
        return []
    edges = np.flatnonzero(values[1:] != values[:-1]) + 1
    bounds = [0, *edges.tolist(), values.size]
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def build_segments(names: list[str], triads: np.ndarray, posterior: np.ndarray, decoded: np.ndarray,
                   silent: np.ndarray, frame_s: float, duration_s: float) -> list[dict[str, Any]]:
    """names[i] is a chord label ("C:maj7", "N"); triads[i] groups labels that share root and triad;
    posterior is (frames, len(names)); decoded holds the chosen label index per frame."""
    path = np.where(silent, -1, decoded)
    segments = []
    for start, end in runs(path):
        span = {"start": round(start * frame_s, 2), "end": round(min(end * frame_s, duration_s), 2)}
        if span["end"] <= span["start"]:
            continue
        chosen = int(path[start])
        if chosen < 0:
            segments.append({**span, "kind": "silent", "chord": None})
            continue
        mean = posterior[start:end].mean(axis=0)
        score = float(mean[chosen])
        triad_score = float(mean[triads == triads[chosen]].sum())
        others = mean.copy()
        others[chosen] = -1.0
        second = int(np.argmax(others))
        level = "high" if score >= HIGH_SCORE else "medium" if triad_score >= HIGH_TRIAD else "low"
        segments.append({
            **span,
            "kind": "none" if names[chosen] == "N" else "chord",
            "chord": None if names[chosen] == "N" else names[chosen],
            "score": round(score, 2), "triad_score": round(min(triad_score, 1.0), 2), "level": level,
            "alt": {"chord": None if names[second] == "N" else names[second], "score": round(float(mean[second]), 2)},
        })
    return segments
