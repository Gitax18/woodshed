"""Mel-Band RoFormer / htdemucs models through ZFTurbo's MSST package (`msst` on PyPI, MIT)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.dsp import resample
from .base import ProgressFn, Separator, Stems

_mps_patched = False


def _patch_mps_complex_scatter() -> None:
    """Give torch a complex `scatter_add_` on Apple GPUs, where it raises "scatter(): Yet not supported for complex".

    Mel-Band RoFormer sums its complex masks with it, and PYTORCH_ENABLE_MPS_FALLBACK doesn't cover this error.
    Adding complex numbers is adding their real and imaginary parts, so do that. Only complex tensors on MPS change.
    """
    global _mps_patched
    import torch

    if _mps_patched or not torch.backends.mps.is_available():
        return
    original = torch.Tensor.scatter_add_

    def scatter_add_(self: Any, dim: int, index: Any, src: Any) -> Any:
        if self.device.type == "mps" and self.is_complex():
            pairs = index.unsqueeze(-1).expand(*index.shape, 2)
            original(torch.view_as_real(self), dim % self.ndim, pairs, torch.view_as_real(src))
            return self
        return original(self, dim, index, src)

    torch.Tensor.scatter_add_ = scatter_add_
    _mps_patched = True


ATTENTION_SLICE_BYTES = 256 * 2**20  # largest attention matrix to build at once on an Apple GPU
_attention_sliced = False


def _slice_mps_attention() -> None:
    """Run RoFormer attention a few bands at a time on Apple GPUs; the result is the same.

    CUDA has memory-efficient attention. MPS builds the whole matrix: bands x heads x frames x frames floats,
    2.2 GB for the guitar model, which pushed a run past 4 GB. Each batch row is independent, so slice the batch.
    """
    global _attention_sliced
    import torch
    from msst.models.bs_roformer.attend import Attend

    if _attention_sliced or not torch.backends.mps.is_available():
        return
    original = Attend.flash_attn

    def flash_attn(self: Any, q: Any, k: Any, v: Any) -> Any:
        rows = q.shape[0]
        step = max(1, ATTENTION_SLICE_BYTES // (q.shape[1] * q.shape[2] * k.shape[2] * q.element_size()))
        if q.device.type != "mps" or rows <= step:
            return original(self, q, k, v)
        return torch.cat([original(self, q[i:i + step], k[i:i + step], v[i:i + step])
                          for i in range(0, rows, step)])

    Attend.flash_attn = flash_attn
    _attention_sliced = True


def _limit_mps_memory(limit_gb: float) -> None:
    """Cap this process's Apple GPU memory: past the cap torch raises "out of memory" instead of filling the Mac's RAM."""
    import torch

    if limit_gb > 0 and torch.backends.mps.is_available():
        recommended = torch.mps.recommended_max_memory()
        torch.mps.set_per_process_memory_fraction(min(1.0, limit_gb * 2**30 / recommended))


class MsstSeparator(Separator):
    """Wraps `msst.Separator`. Device: msst picks CUDA, then MPS, then CPU; `device="cpu"` forces CPU.

    `stems` maps the model's own stem names to ours, e.g. {"guitar": "guitar"}. Unmapped model
    stems (e.g. htdemucs' drums/bass/...) end up in "other".
    """

    def __init__(self, name: str, *, model_type: str, config: Path, checkpoint: Path,
                 stems: dict[str, str], device: str = "auto", use_tta: bool = False,
                 mps_limit_gb: float = 0.0):
        super().__init__(name)
        self.model_type = model_type
        self.config_path = Path(config)
        self.checkpoint_path = Path(checkpoint)
        self.stem_map = dict(stems)
        self.requested_device = device
        self.use_tta = use_tta
        self.mps_limit_gb = mps_limit_gb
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

        _patch_mps_complex_scatter()
        _slice_mps_attention()
        if self.requested_device != "cpu":
            _limit_mps_memory(self.mps_limit_gb)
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
