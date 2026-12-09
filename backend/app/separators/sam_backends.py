"""Ways to run SAM Audio on one mono 48 kHz window.

SAM Audio facts (read from facebookresearch/sam-audio @ bb4c699): the processor downmixes to mono
(`wav.mean(0)`), works at 48 kHz, and `model.separate(batch, predict_spans=, reranking_candidates=)`
returns `.target` / `.residual` (one waveform per batch item) regenerated through a DAC-VAE codec.

Every backend here keeps heavy imports (torch, sam_audio, mlx) inside `load()` so this module can be
imported anywhere, including the GPU service image.
"""

from __future__ import annotations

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


class TorchSamBackend:
    """Official PyTorch implementation. Needs a CUDA GPU (examples call .cuda(); macOS install fails on xformers)."""

    def __init__(self, model_id: str = "facebook/sam-audio-base", device: str = "cuda"):
        self.model_id = model_id
        self.device = device
        self.sample_rate = SAM_SAMPLE_RATE
        self._model: Any = None
        self._processor: Any = None

    def info(self) -> dict[str, Any]:
        return {"backend": "torch", "model_id": self.model_id, "device": self.device}

    def load(self) -> None:
        if self._model is not None:
            return
        from sam_audio import SAMAudio, SAMAudioProcessor

        self._model = SAMAudio.from_pretrained(self.model_id).eval().to(self.device)
        self._processor = SAMAudioProcessor.from_pretrained(self.model_id)
        self.sample_rate = int(self._processor.audio_sampling_rate)

    def unload(self) -> None:
        self._model = self._processor = None

    def separate(self, mono: np.ndarray, description: str, *, reranking_candidates: int = 1,
                 predict_spans: bool = False) -> tuple[np.ndarray, np.ndarray]:
        import torch

        self.load()
        wav = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))[None]  # (1, N) mono
        batch = self._processor(audios=[wav], descriptions=[description]).to(self.device)
        with torch.inference_mode():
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
