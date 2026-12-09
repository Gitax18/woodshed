"""The one interface every model sits behind."""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np

Stems = dict[str, np.ndarray]
ProgressFn = Callable[[float], None]
OTHER = "other"  # reserved stem name: input minus everything this separator extracted


def noop_progress(_: float) -> None:
    pass


class Separator(ABC):
    """separate((2, N) float32 @ 44.1 kHz, targets) -> {target: (2, N), ..., "other": (2, N)}.

    Subclasses implement `_separate` (return only the requested targets) and optionally
    `_load` / `_unload`. The base class validates input, fixes lengths and adds "other" so that
    sum(targets) + other == input exactly.
    """

    sample_rate: int = 44100

    def __init__(self, name: str):
        self.name = name
        self._loaded = False

    # -- metadata -------------------------------------------------------------------------
    @property
    @abstractmethod
    def targets(self) -> frozenset[str]: ...

    @property
    def device(self) -> str:
        return "cpu"

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "kind": type(self).__name__, "targets": sorted(self.targets),
                "device": self.device, "loaded": self._loaded}

    # -- lifecycle ------------------------------------------------------------------------
    def load(self) -> None:
        if not self._loaded:
            self._load()
            self._loaded = True

    def unload(self) -> None:
        if self._loaded:
            self._unload()
            self._loaded = False
            free_accelerator_memory()

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _load(self) -> None:  # noqa: B027 - optional hook  # pragma: no cover
        pass

    def _unload(self) -> None:  # noqa: B027 - optional hook  # pragma: no cover
        pass

    # -- separation -----------------------------------------------------------------------
    def separate(self, audio: np.ndarray, targets: set[str] | None = None,
                 progress: ProgressFn = noop_progress) -> Stems:
        if audio.ndim != 2 or audio.shape[0] != 2:
            raise ValueError(f"{self.name}: expected (2, N) stereo audio, got shape {audio.shape}")
        wanted = set(targets) if targets else set(self.targets)
        unknown = wanted - self.targets
        if unknown:
            raise ValueError(f"{self.name} cannot produce {sorted(unknown)}; it supports {sorted(self.targets)}")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        self.load()
        out = self._separate(audio, wanted, progress)
        n = audio.shape[-1]
        stems: Stems = {}
        for t in sorted(wanted):
            est = np.asarray(out[t], dtype=np.float32)
            if est.ndim == 1:
                est = np.stack([est, est])
            if est.shape[-1] != n:
                est = est[..., :n] if est.shape[-1] > n else np.pad(est, ((0, 0), (0, n - est.shape[-1])))
            stems[t] = est
        stems[OTHER] = audio - sum(stems.values())
        progress(1.0)
        return stems

    @abstractmethod
    def _separate(self, audio: np.ndarray, targets: set[str], progress: ProgressFn) -> Stems: ...


def free_accelerator_memory() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()
