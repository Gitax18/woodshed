from __future__ import annotations

import numpy as np
import pytest
from app.evaluation import hq
from app.separators.ensemble import EnsembleSeparator
from app.separators.fake import FakeSeparator

SR = 44100


def _songs(n: int = 6, sigma_r: float = 0.05, sigma_d: float = 0.10):
    """Two estimators with independent errors of known size: the SDR-optimal RoFormer share is
    sigma_d² / (sigma_r² + sigma_d²) (inverse-variance weighting) = 0.8 for these values."""
    rows = []
    for i in range(n):
        rng = np.random.default_rng(i)
        ref = rng.standard_normal((2, SR)) * 0.2
        mix = ref + rng.standard_normal((2, SR)) * 0.2
        r = ref + rng.standard_normal((2, SR)) * sigma_r
        d = ref + rng.standard_normal((2, SR)) * sigma_d
        rows += hq.grid_rows(f"s{i}", r, d, ref, mix, SR)
    return rows


def test_grid_finds_inverse_variance_weight_and_keeps_hq():
    rows = _songs()
    w, med = hq.best_weight(rows)
    assert w == pytest.approx(0.8, abs=0.05)
    v = hq.verdict(rows, margin_db=0.2, current_w=0.6)
    assert v["keep"] and v["best_w"] == w and v["loo_median"] is not None
    assert v["roformer_median"] > v["demucs_median"] and v["better_single"] == "roformer_guitar_becruily"
    assert v["gain_db"] > 0.5 and f"weights = [{w:g}" in v["config"]
    assert set(v["loo_picks"]) == {f"s{i}" for i in range(6)}


def test_verdict_drops_hq_when_a_single_model_is_best():
    rows = _songs(sigma_r=0.01, sigma_d=1.0)              # Demucs adds nothing
    v = hq.verdict(rows, margin_db=0.2)
    assert not v["keep"] and 'hq_model = ""' in v["config"]


def test_medians_need_every_song_and_loo_needs_two():
    rows = _songs(n=1)
    assert hq.leave_one_out(rows) is None
    rows = _songs(n=3) + [{"song": "extra", "w": 0.33, "sdr": 50.0, "si_sdr": 0, "seg_sdr": 0, "rest_sdr": 0}]
    assert 0.33 not in hq.medians(rows)              # scored on one song only: not comparable


def test_config_weight():
    assert hq.config_weight([0.6, 0.4]) == 0.6
    assert hq.config_weight([3, 1]) == 0.75


def test_grid_matches_ensemble_separator():
    """The grid's blend must be exactly what HQ mode produces in the app."""
    rng = np.random.default_rng(7)
    mix = (rng.standard_normal((2, SR)) * 0.1).astype(np.float32)
    a = FakeSeparator("a", bands={"guitar": (80.0, 5000.0)})
    b = FakeSeparator("b", bands={"guitar": (300.0, 2000.0)})
    ens = EnsembleSeparator("hq", members=[a, b], weights=[0.6, 0.4], target="guitar")
    est = ens.separate(mix, {"guitar"})["guitar"]
    ra, rb = a.separate(mix, {"guitar"})["guitar"], b.separate(mix, {"guitar"})["guitar"]
    ref = ra * 0.9
    row = next(r for r in hq.grid_rows("x", ra, rb, ref, mix, SR, weights=[0.6]))
    from app.evaluation.metrics import sdr
    assert row["sdr"] == pytest.approx(round(sdr(ref, est), 3), abs=1e-3)
