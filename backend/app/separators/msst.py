"""Mel-Band RoFormer / htdemucs models through ZFTurbo's MSST package (`msst` on PyPI, MIT)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.dsp import resample
from .base import ProgressFn, Separator, Stems


class MsstSeparator(Separator):
    """Wraps `msst.Separator`. Device: msst picks CUDA, then MPS, then CPU; `device="cpu"` forces CPU.

    `stems` maps the model's own stem names to ours, e.g. {"guitar": "guitar"}. Unmapped model
    stems (e.g. htdemucs' drums/bass/...) end up in "other".
    """

    def __init__(self, name: str, *, model_type: str, config: Path, checkpoint: Path,
                 stems: dict[str, str], device: str = "auto", use_tta: bool = False):
        super().__init__(name)
        self.model_type = model_type
        self.config_path = Path(config)
        self.checkpoint_path = Path(checkpoint)
        self.stem_map = dict(stems)
        self.requested_device = device
        self.use_tta = use_tta
        self._model: Any = None

    @property
    def targets(self) -> frozenset[str]:
        return frozenset(self.stem_map.values())

    @property
    def device(self) -> str:
        return self._model.device if self._model is not None else self.requested_device

    def info(self) -> dict[str, Any]:
        return super().info() | {"model_type": self.model_type, "config": str(self.config_path),
                                 "checkpoint": str(self.checkpoint_path)}

    def _load(self) -> None:
        for p in (self.config_path, self.checkpoint_path):
            if not p.is_file():
                raise FileNotFoundError(f"{self.name}: {p} not found. Run `make fetch-models` first.")
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        from msst import Separator as MsstModel  # heavy import, deferred

        self._model = MsstModel(
            model_type=self.model_type,
            config_path=self.config_path,
            checkpoint_path=self.checkpoint_path,
            force_cpu=self.requested_device == "cpu",
            use_tta=self.use_tta,
            detailed_progress=False,
        )
        missing = set(self.stem_map) - set(self._model.instruments)
        if missing:
            produced = list(self._model.instruments)
            self._model.close()
            self._model = None
            raise ValueError(
                f"{self.name}: model does not output {sorted(missing)}; it outputs {produced}. "
                f"Fix `stems` for this model in config.toml."
            )

    def _unload(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None

    def _separate(self, audio: np.ndarray, targets: set[str], progress: ProgressFn) -> Stems:
        out = self._model.separate(audio, sample_rate=self.sample_rate)
        model_sr = self._model.sample_rate
        n = audio.shape[-1]
        stems: Stems = {}
        for model_name, ours in self.stem_map.items():
            if ours in targets:
                est = np.asarray(out[model_name], dtype=np.float32)
                stems[ours] = resample(est, model_sr, self.sample_rate, length=n)
        return stems
