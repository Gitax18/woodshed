"""HQ mode: weighted average of several models' estimates of the same target."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import ProgressFn, Separator, Stems


class EnsembleSeparator(Separator):
    def __init__(self, name: str, *, members: list[Separator], weights: list[float], target: str,
                 sequential: bool = True):
        super().__init__(name)
        if len(members) != len(weights) or not members:
            raise ValueError("ensemble needs one weight per member")
        if sum(weights) <= 0:
            raise ValueError("ensemble weights must sum to > 0")
        for m in members:
            if target not in m.targets:
                raise ValueError(f"ensemble member {m.name} cannot produce {target!r}")
        self.members = members
        total = float(sum(weights))
        self.weights = [w / total for w in weights]
        self.target = target
        self.sequential = sequential  # load/unload members one at a time (16 GB machines)

    @property
    def targets(self) -> frozenset[str]:
        return frozenset({self.target})

    @property
    def device(self) -> str:
        return ",".join(sorted({m.device for m in self.members}))

    def info(self) -> dict[str, Any]:
        return super().info() | {"members": [m.name for m in self.members], "weights": self.weights}

    def _unload(self) -> None:
        for m in self.members:
            m.unload()

    def _separate(self, audio: np.ndarray, targets: set[str], progress: ProgressFn) -> Stems:
        acc = np.zeros_like(audio)
        for i, (member, weight) in enumerate(zip(self.members, self.weights, strict=True)):
            est = member.separate(audio, {self.target},
                                  progress=lambda f, i=i: progress((i + f) / len(self.members)))
            acc += weight * est[self.target]
            if self.sequential:
                member.unload()
        return {self.target: acc}
