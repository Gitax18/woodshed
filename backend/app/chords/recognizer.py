"""The real model. Imports torch and lv_chordia: only the worker may import this module.

lv_chordia's own entry point returns bare labels, so this uses its parts: the same CQT, networks, vocabulary
and Viterbi decoder, keeping the probabilities. Its version is pinned in pyproject.toml for that reason.
"""

from __future__ import annotations

import sys
import warnings
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

with warnings.catch_warnings():
    warnings.simplefilter("ignore")   # pydub, imported by lv_chordia, has invalid escape sequences
    import librosa
    from lv_chordia.chord_recognition import MODEL_NAMES
    from lv_chordia.chordnet_ismir_naive import ChordNet
    from lv_chordia.extractors.xhmm_ismir import XHMMDecoder
    from lv_chordia.settings import DEFAULT_HOP_LENGTH as HOP
    from lv_chordia.settings import DEFAULT_SR as SR

from .segments import build_segments, silent_frames

VOCABULARY = "submission"   # lv_chordia's default: triads, 7ths, extensions, sus, slash chords


BLOCK_FRAMES = 1000   # about 23 s


def convolve_in_blocks(conv: torch.nn.Conv2d) -> None:
    """Run a 3x3 convolution block by block along time, with one frame of overlap, so the output is the same.
    On the CPU, convolving a whole song at once takes several GB (9 GB for ten minutes)."""
    whole = conv.forward

    def forward(x: torch.Tensor) -> torch.Tensor:   # (batch, channels, time, pitch)
        length = x.shape[2]
        blocks = []
        for start in range(0, length, BLOCK_FRAMES):
            lo, hi = max(start - 1, 0), min(start + BLOCK_FRAMES + 1, length)
            blocks.append(whole(x[:, :, lo:hi])[:, :, start - lo : start - lo + BLOCK_FRAMES])
        return torch.cat(blocks, dim=2)

    conv.forward = forward


@lru_cache(maxsize=1)
def networks() -> tuple[ChordNet, ...]:
    """The five checkpoints shipped in the wheel, loaded as plain tensors (no pickled code is run)."""
    folder = Path(sys.prefix) / "share" / "lv-chordia" / "cache_data"
    loaded = []
    for name in MODEL_NAMES:
        net = ChordNet(None)
        net.load_state_dict(torch.load(folder / f"{name}.sdict", map_location="cpu", weights_only=True)["net"])
        net.eval()
        for module in net.modules():
            if isinstance(module, torch.nn.Conv2d):
                convolve_in_blocks(module)
        loaded.append(net)
    return tuple(loaded)


@lru_cache(maxsize=1)
def decoder() -> XHMMDecoder:
    return XHMMDecoder(template_file=str(files("lv_chordia.data") / f"{VOCABULARY}_chord_list.txt"))


def analyze_stem(stem: Path) -> tuple[float, list[dict]]:
    audio, rate = sf.read(stem, dtype="float32", always_2d=True)
    mono = soxr.resample(audio.mean(axis=1), rate, SR, quality="HQ")
    cqt = np.abs(librosa.hybrid_cqt(mono, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("F#0"),
                                    n_bins=288, bins_per_octave=36, tuning=None)).T.astype(np.float32)
    frames = torch.from_numpy(cqt)
    with torch.inference_mode():
        outputs = [net.inference(frames) for net in networks()]
    probs = [np.clip(np.mean([out[head] for out in outputs], axis=0), 1e-9, 1.0) for head in range(6)]

    hmm = decoder()
    names, logp = hmm.get_chord_tag_obs(probs)
    posterior = np.exp(logp - logp.max(axis=1, keepdims=True))
    posterior /= posterior.sum(axis=1, keepdims=True)
    index = {name: i for i, name in enumerate(names)}
    path = hmm.decode(probs, np.ones(len(cqt), dtype=np.int8))   # no beat tracking: may change on any frame
    decoded = np.array([index[name] for name in path])
    triads = np.array([int(array[0]) for array, _ in hmm.known_chord_array])

    duration = mono.size / SR
    silent = silent_frames(mono, SR, HOP, len(cqt))
    return duration, build_segments(names, triads, posterior, decoded, silent, HOP / SR, duration)
