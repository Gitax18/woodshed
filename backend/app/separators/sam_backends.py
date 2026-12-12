"""Ways to run SAM Audio on one mono 48 kHz window.

SAM Audio facts (read from facebookresearch/sam-audio @ bb4c699): the processor downmixes to mono
(`wav.mean(0)`), works at 48 kHz, and `model.separate(batch, predict_spans=, reranking_candidates=)`
returns `.target` / `.residual` (one waveform per batch item) regenerated through a DAC-VAE codec.

Every backend here keeps heavy imports (torch, sam_audio, mlx) inside `load()` so this module can be
imported anywhere, including the GPU service image.
"""

from __future__ import annotations

import os
from typing import Any, Protocol

import numpy as np

SAM_SAMPLE_RATE = 48_000


class SamBackend(Protocol):
    sample_rate: int

    def load(self) -> None: ...
    def unload(self) -> None: ...
    def info(self) -> dict[str, Any]: ...

    def separate(self, mono: np.ndarray, description: str, *, reranking_candidates: int = 1,
                 predict_spans: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """mono: (N,) float32 at self.sample_rate -> (target, residual), both (N',) float32."""
        ...


def _first_item(x: Any) -> Any:
    # result.target is a list of tensors (one per batch item) in the current code; README shows a tensor.
    return x[0]


DTYPES = ("float32", "bfloat16", "float16", "auto")
MB = 1024 * 1024


def resolve_dtype(requested: str, capability: tuple[int, int] | None) -> str:
    """Pick the torch dtype name. `auto`: bfloat16 on GPUs with native bf16 (compute capability >= 8.0,
    Ampere and newer), else float32. A T4 (7.5) has no native bf16; asking for bfloat16 explicitly
    still works there through emulation (slower), which is what the Colab profile does to fit 15 GB."""
    requested = (requested or "float32").lower()
    if requested not in DTYPES:
        raise ValueError(f"SAM dtype must be one of {DTYPES}, got {requested!r}")
    if requested != "auto":
        return requested
    return "bfloat16" if capability is not None and capability >= (8, 0) else "float32"


def drop_modules(model: Any, names: list[str] | tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Set the named top-level attributes of `model` to None (to free their memory).
    Returns (dropped, missing). Missing names are reported, not fatal: module names are unverified."""
    dropped, missing = [], []
    for name in names:
        if getattr(model, name, None) is None:
            missing.append(name)
            continue
        setattr(model, name, None)
        dropped.append(name)
    return dropped, missing


def _none_sentinels(kwargs: dict[str, Any]) -> dict[str, Any]:
    # TOML has no null: the string "none" stands for None.
    return {k: (None if isinstance(v, str) and v.lower() == "none" else v) for k, v in kwargs.items()}


class TorchSamBackend:
    """Official PyTorch implementation. Needs a CUDA GPU (examples call .cuda(); macOS install fails on xformers).

    Memory controls (community reports, facebookresearch/sam-audio issue #24): bf16 roughly halves VRAM;
    the span predictor is a large model that only `predict_spans=True` uses; windows of 10-30 s.
    """

    def __init__(self, model_id: str = "facebook/sam-audio-base", device: str = "cuda", *,
                 dtype: str = "float32", drop: list[str] | tuple[str, ...] = (),
                 load_kwargs: dict[str, Any] | None = None):
        self.model_id = model_id
        self.device = device
        self.requested_dtype = dtype
        self.dtype = dtype
        self.drop = list(drop)
        self.load_kwargs = _none_sentinels(dict(load_kwargs or {}))
        self.sample_rate = SAM_SAMPLE_RATE
        self.modules_mb: dict[str, float] = {}
        self.dropped: list[str] = []
        self.missing: list[str] = []
        self._model: Any = None
        self._processor: Any = None
        self._torch_dtype: Any = None

    def info(self) -> dict[str, Any]:
        return {"backend": "torch", "model_id": self.model_id, "device": self.device, "dtype": self.dtype,
                "dropped_modules": self.dropped, "missing_modules": self.missing, "modules_mb": self.modules_mb}

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from huggingface_hub import snapshot_download
        from sam_audio import SAMAudio, SAMAudioProcessor

        capability = torch.cuda.get_device_capability() if self.device.startswith("cuda") and \
            torch.cuda.is_available() else None
        self.dtype = resolve_dtype(self.requested_dtype, capability)
        self._torch_dtype = getattr(torch, self.dtype)
        # huggingface_hub >= 1.0 strips `proxies` and `resume_download` from `from_pretrained`, but SAM's loader
        # requires both. So download the files here and call that loader directly (for a local folder it ignores them).
        path = self.model_id if os.path.isdir(self.model_id) else snapshot_download(self.model_id)
        model = SAMAudio._from_pretrained(model_id=path, cache_dir=None, force_download=False, proxies=None,
                                          resume_download=False, local_files_only=False, token=None,
                                          **self.load_kwargs)
        self.modules_mb = {name: round(sum(p.numel() * p.element_size() for p in child.parameters()) / MB, 1)
                           for name, child in model.named_children()}
        self.dropped, self.missing = drop_modules(model, self.drop)
        if self.missing:
            print(f"[sam] drop_modules: no submodule named {self.missing}; top-level submodules are "
                  f"{sorted(self.modules_mb)}", flush=True)
        self._model = model.eval().to(self.device, dtype=self._torch_dtype)
        self._processor = SAMAudioProcessor.from_pretrained(path)
        self.sample_rate = int(self._processor.audio_sampling_rate)

    def unload(self) -> None:
        self._model = self._processor = None

    def separate(self, mono: np.ndarray, description: str, *, reranking_candidates: int = 1,
                 predict_spans: bool = False) -> tuple[np.ndarray, np.ndarray]:
        import torch

        self.load()
        wav = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))[None]  # (1, N) mono
        batch = self._processor(audios=[wav], descriptions=[description]).to(self.device)
        device_type = self.device.split(":")[0]
        with torch.inference_mode(), torch.autocast(device_type=device_type, dtype=self._torch_dtype,
                                                    enabled=self.dtype != "float32"):
            result = self._model.separate(batch, predict_spans=predict_spans,
                                          reranking_candidates=reranking_candidates)
        target = _first_item(result.target).float().cpu().numpy().reshape(-1)
        residual = _first_item(result.residual).float().cpu().numpy().reshape(-1)
        return target, residual


class MlxSamBackend:
    """mlx-audio's port (Blaizzy/mlx-audio, mlx_audio.sts.SAMAudio) for Apple Silicon. Experimental.

    `SAMAudio.from_pretrained` accepts the official HF id (gated) or an mlx-community conversion.
    We call `separate_long` with a window >= the input so it runs one pass; chunking stays ours.
    """

    def __init__(self, model_id: str = "facebook/sam-audio-base"):
        self.model_id = model_id
        self.sample_rate = SAM_SAMPLE_RATE
        self._model: Any = None

    def info(self) -> dict[str, Any]:
        return {"backend": "mlx", "model_id": self.model_id, "device": "mlx"}

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_audio.sts import SAMAudio

        self._model = SAMAudio.from_pretrained(self.model_id)
        self.sample_rate = int(self._model.sample_rate)

    def unload(self) -> None:
        self._model = None

    def separate(self, mono: np.ndarray, description: str, *, reranking_candidates: int = 1,
                 predict_spans: bool = False) -> tuple[np.ndarray, np.ndarray]:
        import mlx.core as mx

        self.load()
        seconds = len(mono) / self.sample_rate
        audio = mx.array(np.ascontiguousarray(mono, dtype=np.float32)[None, None, :])  # (B=1, 1, N)
        result = self._model.separate_long(audios=audio, descriptions=[description],
                                           chunk_seconds=seconds + 1.0, overlap_seconds=0.5)
        target = np.array(result.target[0], dtype=np.float32).reshape(-1)
        residual = np.array(result.residual[0], dtype=np.float32).reshape(-1)
        return target, residual
