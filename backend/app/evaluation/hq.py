"""HQ mode = w·RoFormer + (1−w)·Demucs on the guitar stem (EnsembleSeparator). It is linear, so the weight
grid is scored from the two single-model estimates of each song: no extra model runs.

`w` is always the RoFormer share; w = 1 is RoFormer alone and w = 0 is Demucs alone, so the single models
are part of the same grid and every comparison uses identical audio.
"""

from __future__ import annotations

import statistics
from typing import Any

import numpy as np

from .metrics import score

GRID = [round(i * 0.05, 2) for i in range(21)]
DEFAULT_MARGIN_DB = 0.2


def config_weight(weights: list[float]) -> float:
    """[roformer, demucs] weights from config.toml -> the RoFormer share."""
    total = float(sum(weights))
    return round(float(weights[0]) / total, 4) if total > 0 else 0.5


def grid_rows(song: str, roformer: np.ndarray, demucs: np.ndarray, ref: np.ndarray, mix: np.ndarray,
              sample_rate: int, weights: list[float] | None = None) -> list[dict[str, Any]]:
    """One row per weight: guitar metrics, plus the SDR of the matching `rest` (= mix − guitar estimate)."""
    rows = []
    rest_ref = mix - ref
    for w in sorted(set(weights or GRID)):
        est = (w * roformer.astype(np.float64) + (1 - w) * demucs.astype(np.float64))
        g = score(ref, est, mix, sample_rate)
        r = score(rest_ref, mix - est, mix, sample_rate)
        rows.append({"song": song, "w": w, "sdr": g["sdr"], "si_sdr": g["si_sdr"], "seg_sdr": g["seg_sdr"],
                     "rest_sdr": r["sdr"]})
    return rows


def _by_w(rows: list[dict[str, Any]], exclude: str | None = None) -> dict[float, list[float]]:
    out: dict[float, list[float]] = {}
    for r in rows:
        if r["song"] != exclude and r.get("sdr") is not None:
            out.setdefault(float(r["w"]), []).append(float(r["sdr"]))
    return out


def medians(rows: list[dict[str, Any]], exclude: str | None = None) -> dict[float, float]:
    by_w = _by_w(rows, exclude)
    n = max((len(v) for v in by_w.values()), default=0)
    # only weights scored on every song, so medians are comparable
    return {w: statistics.median(v) for w, v in sorted(by_w.items()) if len(v) == n and n}


def best_weight(rows: list[dict[str, Any]], exclude: str | None = None) -> tuple[float, float] | None:
    """(w, median guitar SDR) with the highest median; ties go to the weight nearest 0.5 (a real blend)."""
    med = medians(rows, exclude)
    if not med:
        return None
    w = max(med, key=lambda k: (round(med[k], 6), -abs(k - 0.5)))
    return w, med[w]


def leave_one_out(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """For each song, choose w on the other songs and score this song at that w. Median of those scores is
    an honest estimate of HQ on an unseen song."""
    songs = sorted({r["song"] for r in rows if r.get("sdr") is not None})
    if len(songs) < 2:
        return None
    lookup = {(r["song"], float(r["w"])): r["sdr"] for r in rows}
    picks, scores = {}, []
    for s in songs:
        b = best_weight(rows, exclude=s)
        if b is None:
            continue
        picks[s] = b[0]
        val = lookup.get((s, b[0]))
        if val is not None:
            scores.append(float(val))
    if not scores:
        return None
    return {"median_sdr": statistics.median(scores), "picks": picks}


def verdict(rows: list[dict[str, Any]], margin_db: float = DEFAULT_MARGIN_DB,
            current_w: float | None = None) -> dict[str, Any] | None:
    med = medians(rows)
    if 1.0 not in med or 0.0 not in med:
        return None
    best = best_weight(rows)
    assert best is not None
    loo = leave_one_out(rows)
    single = max(med[1.0], med[0.0])
    hq_score = loo["median_sdr"] if loo else best[1]
    keep = hq_score - single >= margin_db and 0.0 < best[0] < 1.0
    songs = len({r["song"] for r in rows if r.get("sdr") is not None})
    return {
        "songs": songs,
        "roformer_median": med[1.0], "demucs_median": med[0.0],
        "best_w": best[0], "best_median": best[1],
        "loo_median": loo["median_sdr"] if loo else None, "loo_picks": loo["picks"] if loo else {},
        "current_w": current_w, "current_median": med.get(current_w) if current_w is not None else None,
        "margin_db": margin_db, "gain_db": hq_score - single, "keep": keep,
        "config": (f'[models.hq_guitar]\nweights = [{best[0]:g}, {round(1 - best[0], 4):g}]' if keep
                   else '[pipeline]\nhq_model = ""   # HQ dropped: it did not beat the better single model'),
        "better_single": "roformer_guitar_becruily" if med[1.0] >= med[0.0] else "demucs_6s",
    }
