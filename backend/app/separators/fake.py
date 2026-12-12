"""Weight-free stand-ins (band-pass "models") so tests and `make dev-fake` exercise all the plumbing."""

from __future__ import annotations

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

