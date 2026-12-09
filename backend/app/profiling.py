"""Peak memory measurement for the spike and eval: process RSS, MPS and CUDA allocations.

On Apple Silicon, GPU (MPS) allocations live in unified memory and are not fully reflected in RSS,
so `torch.mps.driver_allocated_memory()` is sampled alongside RSS. CUDA uses the allocator's
exact peak counter. MLX memory shows up in RSS only (approximate).
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass
from typing import Any

import psutil

MB = 1024 * 1024


@dataclass
class MemoryReport:
    rss_start_mb: float = 0.0
    rss_peak_mb: float = 0.0
    mps_peak_mb: float | None = None
    cuda_peak_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 1) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        return None
    return torch


class PeakMemory:
    """Context manager: samples memory every `interval_s` on a background thread."""

    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.report = MemoryReport()
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        torch = _torch()
        self._mps = bool(torch and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        self._cuda = bool(torch and torch.cuda.is_available())

    def _sample(self) -> None:
        rss = self._proc.memory_info().rss / MB
        self.report.rss_peak_mb = max(self.report.rss_peak_mb, rss)
        if self._mps:
            mps = _torch().mps.driver_allocated_memory() / MB
            self.report.mps_peak_mb = max(self.report.mps_peak_mb or 0.0, mps)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def __enter__(self) -> "PeakMemory":
        self.report.rss_start_mb = self._proc.memory_info().rss / MB
        if self._cuda:
            _torch().cuda.reset_peak_memory_stats()
        self._sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()
        self._sample()
        if self._cuda:
            self.report.cuda_peak_mb = _torch().cuda.max_memory_allocated() / MB


class Timer:
    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc: object) -> None:
        self.seconds = time.perf_counter() - self.start
