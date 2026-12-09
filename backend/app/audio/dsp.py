"""Small numpy DSP toolkit: resampling, STFT/iSTFT, soft masks."""

from __future__ import annotations

import numpy as np
import soxr

EPS = 1e-10


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Trim or zero-pad the last axis to exactly n samples."""
    cur = x.shape[-1]
    if cur == n:
        return x
    if cur > n:
        return x[..., :n]
    pad = [(0, 0)] * (x.ndim - 1) + [(0, n - cur)]
    return np.pad(x, pad)


def resample(x: np.ndarray, sr_in: int, sr_out: int, length: int | None = None) -> np.ndarray:
    """Resample a (N,) or (C, N) array. Optionally force the output length."""
    if sr_in == sr_out:
        y = x
    elif x.ndim == 1:
        y = soxr.resample(x, sr_in, sr_out, quality="HQ")
    else:
        y = soxr.resample(np.ascontiguousarray(x.T), sr_in, sr_out, quality="HQ").T
    y = np.ascontiguousarray(y, dtype=np.float32)
    return fit_length(y, length) if length is not None else y


def _window(n_fft: int) -> np.ndarray:
    return np.hanning(n_fft + 1)[:-1].astype(np.float32)  # periodic Hann


def stft(x: np.ndarray, n_fft: int = 4096, hop: int = 1024) -> np.ndarray:
    """(N,) real -> (F, T) complex. Centered frames, zero padded."""
    if n_fft % hop:
        raise ValueError("n_fft must be a multiple of hop")
    n = x.shape[-1]
    n_frames = int(np.ceil(n / hop)) + 1
    total = (n_frames - 1) * hop + n_fft
    xp = np.zeros(total, dtype=np.float32)
    xp[n_fft // 2 : n_fft // 2 + n] = x
    frames = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop][:n_frames]
    return np.fft.rfft(frames * _window(n_fft), axis=-1).T


def istft(spec: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    """(F, T) complex -> (length,) real; weighted overlap-add with window-sum normalisation."""
    win = _window(n_fft)
    frames = np.fft.irfft(spec.T, n=n_fft, axis=-1).astype(np.float32) * win  # (T, n_fft)
    n_frames, k = frames.shape[0], n_fft // hop
    out = np.zeros((n_frames + k - 1, hop), dtype=np.float32)
    wsum = np.zeros_like(out)
    fr = frames.reshape(n_frames, k, hop)
    w2 = (win * win).reshape(k, hop)
    for j in range(k):
        out[j : j + n_frames] += fr[:, j]
        wsum[j : j + n_frames] += w2[j]
    y = out.reshape(-1) / np.maximum(wsum.reshape(-1), EPS)
    return fit_length(y[n_fft // 2 :], length)


def soft_mask_extract(
    mix: np.ndarray, target_est: np.ndarray, residual_est: np.ndarray,
    n_fft: int = 4096, hop: int = 1024, power: float = 2.0,
) -> np.ndarray:
    """Turn (mono) target/residual estimates into a soft T-F mask and apply it to every channel of `mix`.

    mix: (C, N); target_est, residual_est: (N,). Returns the (C, N) target; the caller takes
    `mix - target` as the remainder, so target + remainder == mix exactly.
    """
    n = mix.shape[-1]
    t = np.abs(stft(fit_length(target_est, n), n_fft, hop)) ** power
    r = np.abs(stft(fit_length(residual_est, n), n_fft, hop)) ** power
    mask = (t / (t + r + EPS)).astype(np.float32)
    return np.stack([istft(stft(ch, n_fft, hop) * mask, n_fft, hop, n) for ch in mix]).astype(np.float32)


def band_extract(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Brick-wall band-pass via STFT mask. (C, N) or (N,). Used by the weight-free stand-in models."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mask = ((freqs >= lo_hz) & (freqs < hi_hz)).astype(np.float32)[:, None]
    chans = x[None] if x.ndim == 1 else x
    out = np.stack([istft(stft(ch, n_fft, hop) * mask, n_fft, hop, x.shape[-1]) for ch in chans])
    return out[0] if x.ndim == 1 else out


def energy_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(np.square(x, dtype=np.float64)) + EPS))
