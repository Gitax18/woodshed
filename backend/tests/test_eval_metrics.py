from __future__ import annotations

import numpy as np
import pytest
from app.evaluation import metrics

SR = 44100


def _sig(seconds: float = 3.0, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((2, int(SR * seconds))) * 0.1


def test_sdr_known_noise_level():
    ref = _sig()
    noise = _sig(seed=1)
    noise *= np.sqrt(np.sum(ref**2) / np.sum(noise**2)) * 10 ** (-20 / 20)   # exactly 20 dB below the reference
    assert metrics.sdr(ref, ref + noise) == pytest.approx(20.0, abs=1e-6)
    assert metrics.sdr(ref, ref) > 100
    assert metrics.sdr(ref, np.zeros_like(ref)) == pytest.approx(0.0, abs=1e-6)


def test_si_sdr_ignores_gain_but_sdr_does_not():
    ref = _sig()
    est = ref + 0.01 * _sig(seed=2)
    assert metrics.si_sdr(ref, 0.5 * est) == pytest.approx(metrics.si_sdr(ref, est), abs=1e-6)
    assert metrics.sdr(ref, 0.5 * est) < metrics.sdr(ref, est) - 5


def test_shape_mismatch_and_mono():
    with pytest.raises(ValueError):
        metrics.sdr(np.zeros((2, 10)), np.zeros((2, 11)))
    mono = np.ones(100)
    assert metrics.sdr(mono, mono) > 100


def test_segment_median_skips_silence():
    ref = _sig(4.0)
    ref[:, : 2 * SR] = 0.0                       # first two seconds silent
    est = ref.copy()
    est[:, : 2 * SR] = 0.5                       # garbage where the reference is silent: not counted
    est[:, 2 * SR:] += 0.001 * _sig(2.0, seed=3)
    segs = metrics.segment_sdrs(ref, est, SR)
    assert len(segs) == 2 and min(segs) > 30
    assert metrics.segment_sdr_median(np.zeros((2, SR)), np.zeros((2, SR)), SR) is None


def test_score_present_and_absent_reference():
    mix = _sig(seed=4)
    ref = 0.5 * mix
    row = metrics.score(ref, 0.5 * mix, mix, SR)
    assert row["sdr"] > 100 and row["leak_db"] is None and row["seg_sdr"] is not None
    absent = metrics.score(np.zeros_like(mix), 0.1 * mix, mix, SR)
    assert absent["sdr"] is None and absent["leak_db"] == pytest.approx(-20.0, abs=0.01)
    silent_est = metrics.score(np.zeros_like(mix), np.zeros_like(mix), mix, SR)
    assert silent_est["leak_db"] < -150
