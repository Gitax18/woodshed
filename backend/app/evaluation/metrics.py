"""Separation metrics in plain numpy. Arrays are (channels, samples) float, reference first.

- `sdr`: the MDX-challenge "new SDR": 10·log10(Σs² / Σ(s−ŝ)²) over the whole (stereo) signal. No
  projection or distortion filter (unlike BSSEval's SDR), so it is fast, deterministic and comparable
  with published MDX/MVSEP numbers.
- `si_sdr`: scale-invariant SDR (Le Roux et al. 2019), per channel after removing the mean, averaged.
  Ignores overall gain, so it tells "wrong sound" apart from "right sound, wrong level".
- `segment_sdr_median`: SDR in 1 s windows, median over the windows where the reference is audible
  (like museval's per-frame median). Robust to one loud mistake dominating a whole-track score.
- `level_db`: RMS level in dBFS; used for leakage (estimate level where the reference is silent).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

EPS = 1e-8
SILENT_DB = -60.0          # a reference quieter than this (RMS, dBFS) counts as silent
SEGMENT_S = 1.0


def _f64(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    return a[None, :] if a.ndim == 1 else a


def _check(ref: np.ndarray, est: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, e = _f64(ref), _f64(est)
    if r.shape != e.shape:
        raise ValueError(f"reference {r.shape} and estimate {e.shape} differ in shape")
    return r, e


def sdr(ref: np.ndarray, est: np.ndarray) -> float:
    r, e = _check(ref, est)
    return float(10 * np.log10((np.sum(r * r) + EPS) / (np.sum((r - e) ** 2) + EPS)))


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    r, e = _check(ref, est)
    vals = []
    for rc, ec in zip(r, e, strict=True):
        rc, ec = rc - rc.mean(), ec - ec.mean()
        alpha = float(np.dot(ec, rc) / (np.dot(rc, rc) + EPS))
        target = alpha * rc
        noise = ec - target
        vals.append(10 * np.log10((np.dot(target, target) + EPS) / (np.dot(noise, noise) + EPS)))
    return float(np.mean(vals))


def level_db(x: np.ndarray) -> float:
    a = _f64(x)
    if a.size == 0:
        return -math.inf
    return float(10 * np.log10(np.mean(a * a) + 1e-20))


def segment_sdrs(ref: np.ndarray, est: np.ndarray, sample_rate: int, segment_s: float = SEGMENT_S,
                 silent_db: float = SILENT_DB) -> list[float]:
    """SDR of each full window where the reference is louder than `silent_db`."""
    r, e = _check(ref, est)
    hop = max(1, int(round(segment_s * sample_rate)))
    out = []
    for start in range(0, r.shape[1] - hop + 1, hop):
        rs, es = r[:, start:start + hop], e[:, start:start + hop]
        if level_db(rs) < silent_db:
            continue
        out.append(sdr(rs, es))
    return out


def segment_sdr_median(ref: np.ndarray, est: np.ndarray, sample_rate: int, **kw: Any) -> float | None:
    vals = segment_sdrs(ref, est, sample_rate, **kw)
    return float(np.median(vals)) if vals else None


def is_silent(x: np.ndarray, silent_db: float = SILENT_DB) -> bool:
    return level_db(x) < silent_db


def score(ref: np.ndarray, est: np.ndarray, mix: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """All metrics for one estimate. When the reference is silent only leakage is meaningful:
    `leak_db` = estimate level relative to the mix (lower is better); the SDR fields are None."""
    ref_db, est_db, mix_db = level_db(ref), level_db(est), level_db(mix)
    row: dict[str, Any] = {"ref_db": _r(ref_db), "est_db": _r(est_db), "leak_db": None,
                           "sdr": None, "si_sdr": None, "seg_sdr": None}
    if ref_db < SILENT_DB:
        row["leak_db"] = _r(est_db - mix_db)
        return row
    row["sdr"] = _r(sdr(ref, est))
    row["si_sdr"] = _r(si_sdr(ref, est))
    row["seg_sdr"] = _r(segment_sdr_median(ref, est, sample_rate))
    return row


def _r(v: float | None) -> float | None:
    if v is None or not math.isfinite(v):
        return None if v is None or math.isnan(v) else round(max(min(v, 999.0), -999.0), 3)
    return round(v, 3)
