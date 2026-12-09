"""Overlap-add processing of long signals in fixed windows.

Used for SAM Audio only: MSST (RoFormer, htdemucs) already chunks internally.
Neighbouring windows are crossfaded with complementary raised-cosine ramps (sin^2 / cos^2,
which sum to 1 because both windows estimate the *same* signal), then normalised by the summed
weights, so an identity `fn` reproduces the input exactly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .dsp import EPS, fit_length

ChunkFn = Callable[[np.ndarray], dict[str, np.ndarray]]


def chunk_spans(n: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    if chunk <= 0 or overlap < 0 or overlap >= chunk:
        raise ValueError(f"need 0 <= overlap < chunk (got chunk={chunk}, overlap={overlap})")
    if n <= chunk:
        return [(0, n)]
    hop = chunk - overlap
    starts = list(range(0, n - chunk, hop))
    if not starts or starts[-1] != n - chunk:
        starts.append(n - chunk)  # last window ends exactly at n (full-length context)
    return [(s, s + chunk) for s in starts]


def _fade_in(length: int) -> np.ndarray:
    k = (np.arange(length, dtype=np.float64) + 0.5) / length
    return np.sin(0.5 * np.pi * k) ** 2


def overlap_add(
    x: np.ndarray, chunk: int, overlap: int, fn: ChunkFn,
    progress: Callable[[float], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run `fn` on windows of x (shape (..., N)) and crossfade its outputs back to length N."""
    n = x.shape[-1]
    spans = chunk_spans(n, chunk, overlap)
    acc: dict[str, np.ndarray] = {}
    wsum = np.zeros(n, dtype=np.float64)
    for i, (s, e) in enumerate(spans):
        w = np.ones(e - s, dtype=np.float64)
        if i > 0 and (lap := spans[i - 1][1] - s) > 0:
            w[:lap] *= _fade_in(lap)
        if i < len(spans) - 1 and (lap := e - spans[i + 1][0]) > 0:
            w[-lap:] *= 1.0 - _fade_in(lap)
        for key, val in fn(x[..., s:e]).items():
            val = fit_length(np.asarray(val, dtype=np.float64), e - s)
            if key not in acc:
                acc[key] = np.zeros(val.shape[:-1] + (n,), dtype=np.float64)
            acc[key][..., s:e] += val * w
        wsum[s:e] += w
        if progress:
            progress((i + 1) / len(spans))
    return {k: (v / np.maximum(wsum, EPS)).astype(np.float32) for k, v in acc.items()}
