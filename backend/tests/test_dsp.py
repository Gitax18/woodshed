import numpy as np
from app.audio.dsp import band_extract, fit_length, istft, resample, stft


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


def test_band_extract_isolates_band():
    sr = 44100
    t = np.arange(sr) / sr
    low, high = np.sin(2 * np.pi * 200 * t), np.sin(2 * np.pi * 8000 * t)
    out = band_extract((low + high).astype(np.float32), sr, 50, 1000)
    assert np.corrcoef(out[2048:-2048], low[2048:-2048])[0, 1] > 0.99
