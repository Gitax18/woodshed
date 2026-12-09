"""Weight-free stand-ins (band-pass "models") so tests and `spike --fake` exercise all the plumbing."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..audio.dsp import band_extract
from .base import ProgressFn, Separator, Stems


class FakeSeparator(Separator):
    """Each target is a frequency band of the input. Deterministic and fast."""

    def __init__(self, name: str, *, bands: dict[str, tuple[float, float]]):
        super().__init__(name)
        self.bands = {k: (float(v[0]), float(v[1])) for k, v in bands.items()}

    @property
    def targets(self) -> frozenset[str]:
        return frozenset(self.bands)

    def _separate(self, audio: np.ndarray, targets: set[str], progress: ProgressFn) -> Stems:
        return {t: band_extract(audio, self.sample_rate, *self.bands[t]) for t in targets}


class FakeSamBackend:
    """Mimics a SAM backend: mono in at 48 kHz, (target, residual) out. Picks the band from the prompt words."""

    KEYWORD_BANDS = {"ukulele": (250.0, 2000.0), "electric": (1000.0, 6000.0), "acoustic": (80.0, 1000.0),
                     "guitar": (80.0, 5000.0)}

    def __init__(self, sample_rate: int = 48_000):
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, int]] = []

    def info(self) -> dict[str, Any]:
        return {"backend": "fake", "device": "cpu"}

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def separate(self, mono: np.ndarray, description: str, *, reranking_candidates: int = 1,
                 predict_spans: bool = False) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append((description, len(mono)))
        band = next((b for k, b in self.KEYWORD_BANDS.items() if k in description.lower()), (100.0, 3000.0))
        target = band_extract(np.asarray(mono, dtype=np.float32), self.sample_rate, *band)
        return target, mono - target
