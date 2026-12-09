import numpy as np
import pytest
from app.audio.chunking import chunk_spans, overlap_add
from app.audio.dsp import band_extract, fit_length, istft, resample, soft_mask_extract, stft


@pytest.mark.parametrize("n", [1, 999, 1000, 1001, 4321, 10_000])
def test_chunk_spans_cover_signal(n):
    spans = chunk_spans(n, chunk=1000, overlap=200)
    assert spans[0][0] == 0 and spans[-1][1] == n
    for (_, e0), (s1, _) in zip(spans, spans[1:], strict=False):
        assert s1 <= e0, "gap between windows"
    assert all(e - s == min(1000, n) for s, e in spans)


def test_chunk_spans_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_spans(100, chunk=10, overlap=10)


@pytest.mark.parametrize("n", [500, 1000, 3333, 12_345])
def test_overlap_add_identity_is_exact(n):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, n)).astype(np.float32)
    calls = []
    out = overlap_add(x, 1000, 250, lambda c: {"y": c}, progress=calls.append)
    np.testing.assert_allclose(out["y"], x, atol=1e-6)
    assert calls[-1] == pytest.approx(1.0) and calls == sorted(calls)


def test_overlap_add_crossfades_between_windows():
    x = np.zeros(2800, dtype=np.float32)  # 4 windows on a regular hop: only pairs overlap
    # each window returns its own index as a constant: the seam should ramp, not jump
    counter = iter(range(10))
    out = overlap_add(x, 1000, 400, lambda c: {"y": np.full(c.shape, float(next(counter)))})["y"]
    assert np.all(np.diff(out) >= -1e-6) and np.max(np.diff(out)) < 0.05


def test_stft_roundtrip():
    x = np.random.default_rng(2).standard_normal(44100).astype(np.float32)
    y = istft(stft(x, 4096, 1024), 4096, 1024, len(x))
    np.testing.assert_allclose(y, x, atol=1e-4)


def test_resample_and_fit_length():
    x = np.random.default_rng(3).standard_normal((2, 44100)).astype(np.float32)
    y = resample(x, 44100, 48000)
    assert y.shape[0] == 2 and abs(y.shape[1] - 48000) <= 1
    assert resample(x, 44100, 48000, length=48010).shape == (2, 48010)
    assert fit_length(x, 10).shape == (2, 10)


def test_soft_mask_extract_recovers_target_and_partitions(mix):
    sr = 44100
    t = np.arange(mix.shape[1]) / sr
    target_true = np.stack([0.3 * np.sin(2 * np.pi * 300 * t), 0.1 * np.sin(2 * np.pi * 300 * t)]).astype(np.float32)
    other_true = np.stack([0.3 * np.sin(2 * np.pi * 5000 * t)] * 2).astype(np.float32)
    stereo_mix = target_true + other_true
    # perfect *mono* estimates: the mask should still restore the stereo image of the target
    est = soft_mask_extract(stereo_mix, target_true.mean(0), other_true.mean(0))
    err = est - target_true
    sdr = 10 * np.log10(np.sum(target_true**2) / np.sum(err**2))
    assert sdr > 25, sdr
    assert np.allclose(est[0].std() / est[1].std(), 3.0, rtol=0.05)  # left/right balance preserved


def test_band_extract_isolates_band():
    sr = 44100
    t = np.arange(sr) / sr
    low, high = np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 8000 * t)
    out = band_extract((low + high).astype(np.float32), sr, 50, 1000)
    assert np.corrcoef(out[2048:-2048], low[2048:-2048])[0, 1] > 0.99
