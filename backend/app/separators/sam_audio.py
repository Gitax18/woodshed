"""SAM Audio (text-prompted) as a Separator: one prompt per target, chunked, stereo-preserving."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..audio.chunking import overlap_add
from ..audio.dsp import resample, soft_mask_extract
from .base import ProgressFn, Separator, Stems, free_accelerator_memory
from .sam_backends import SamBackend

OUTPUT_MODES = ("mask", "raw")


def is_out_of_memory(err: BaseException) -> bool:
    """torch.cuda.OutOfMemoryError (and MPS/MLX "out of memory" errors) without importing torch."""
    return type(err).__name__ == "OutOfMemoryError" or "out of memory" in str(err).lower()


class SamAudioSeparator(Separator):
    """Runs each requested target's prompt over overlapping windows.

    Per window (44.1 kHz stereo in): downmix -> resample to the backend rate (48 kHz) -> SAM ->
    target/residual (mono, codec-regenerated) -> back to 44.1 kHz, then
      output_mode="mask": a soft T-F mask |T|^2 / (|T|^2 + |R|^2) is applied to the *stereo input*,
                          so stereo is kept and target + other == input exactly;
      output_mode="raw":  SAM's own mono target, duplicated to both channels.
    Windows are crossfaded (see audio/chunking.py).

    Several targets in one call are independent SAM passes over the same input, so they may
    overlap; the pipeline always asks for one target per call.

    On a GPU out-of-memory error the window length is halved and the target is redone, down to
    `min_chunk_s` (then the error is raised). The shorter window is kept for later calls.
    """

    def __init__(self, name: str, *, backend: SamBackend, prompts: dict[str, str], chunk_s: float = 20.0,
                 overlap_s: float = 2.0, output_mode: str = "mask", reranking_candidates: int = 1,
                 predict_spans: bool = False, min_chunk_s: float = 5.0):
        super().__init__(name)
        if output_mode not in OUTPUT_MODES:
            raise ValueError(f"output_mode must be one of {OUTPUT_MODES}")
        self.backend = backend
        self.prompts = dict(prompts)
        self.chunk_s = chunk_s
        self.overlap_s = overlap_s
        self.output_mode = output_mode
        self.reranking_candidates = reranking_candidates
        self.predict_spans = predict_spans
        self.min_chunk_s = min(min_chunk_s, chunk_s)
        self.oom_retries = 0

    @property
    def targets(self) -> frozenset[str]:
        return frozenset(self.prompts)

    @property
    def device(self) -> str:
        return str(self.backend.info().get("device", self.backend.info().get("backend", "?")))

    def info(self) -> dict[str, Any]:
        return super().info() | {
            "backend": self.backend.info(), "prompts": self.prompts, "chunk_s": self.chunk_s,
            "overlap_s": self.overlap_s, "output_mode": self.output_mode,
            "reranking_candidates": self.reranking_candidates, "predict_spans": self.predict_spans,
            "min_chunk_s": self.min_chunk_s, "oom_retries": self.oom_retries,
        }

    def _load(self) -> None:
        self.backend.load()

    def _unload(self) -> None:
        self.backend.unload()

    def _window(self, chunk: np.ndarray, description: str) -> dict[str, np.ndarray]:
        n, sr, bsr = chunk.shape[-1], self.sample_rate, self.backend.sample_rate
        mono = resample(chunk.mean(axis=0), sr, bsr)
        target, residual = self.backend.separate(
            mono, description, reranking_candidates=self.reranking_candidates, predict_spans=self.predict_spans
        )
        target = resample(np.asarray(target, dtype=np.float32), bsr, sr, length=n)
        if self.output_mode == "raw":
            return {"target": np.stack([target, target])}
        residual = resample(np.asarray(residual, dtype=np.float32), bsr, sr, length=n)
        return {"target": soft_mask_extract(chunk, target, residual)}

    def _separate(self, audio: np.ndarray, targets: set[str], progress: ProgressFn) -> Stems:
        ordered = sorted(targets)
        stems: Stems = {}
        for i, target in enumerate(ordered):
            def sub_progress(frac: float, i: int = i) -> None:
                progress((i + frac) / len(ordered))

            stems[target] = self._separate_target(audio, self.prompts[target], sub_progress)
        return stems

    def _separate_target(self, audio: np.ndarray, description: str, progress: ProgressFn) -> np.ndarray:
        while True:
            chunk = int(self.chunk_s * self.sample_rate)
            overlap = min(int(self.overlap_s * self.sample_rate), chunk // 2)
            try:
                out = overlap_add(audio, chunk, overlap, lambda c: self._window(c, description), progress=progress)
                return out["target"]
            except Exception as err:
                if not is_out_of_memory(err) or self.chunk_s / 2 < self.min_chunk_s:
                    raise
                free_accelerator_memory()
                self.chunk_s /= 2
                self.oom_retries += 1
                print(f"[sam] out of memory; retrying '{description}' with {self.chunk_s:g} s windows", flush=True)
