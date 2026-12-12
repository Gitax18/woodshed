"""Build separators by name from config.toml."""

from __future__ import annotations

from typing import Any

from ..config import AppConfig
from .base import Separator
from .ensemble import EnsembleSeparator
from .fake import FakeSamBackend, FakeSeparator
from .msst import MsstSeparator
from .sam_audio import SamAudioSeparator
from .sam_backends import MlxSamBackend, SamBackend, TorchSamBackend

SAM_BACKENDS = ("remote", "torch", "mlx", "fake", "none")
# Stand-ins used by `--fake`: every real model name -> a weight-free model with the same targets.
FAKE_SUBSTITUTES = {"msst": {"guitar": "fake_guitar", "vocals": "fake_vocals"}}


class SamUnavailable(RuntimeError):
    pass


def make_sam_backend(spec: dict[str, Any], backend: str | None = None) -> SamBackend:
    kind = (backend or spec.get("backend") or "none").lower()
    model_id = spec.get("model_id", "facebook/sam-audio-base")
    if kind == "remote":
        from .remote import RemoteSamBackend

        return RemoteSamBackend(spec["remote_url"], spec.get("remote_token", ""))
    if kind == "torch":
        return TorchSamBackend(model_id, device=spec.get("device", "cuda"), dtype=spec.get("dtype", "float32"),
                               drop=list(spec.get("drop_modules", [])), load_kwargs=spec.get("load_kwargs", {}))
    if kind == "mlx":
        return MlxSamBackend(model_id)
    if kind == "fake":
        return FakeSamBackend()
    if kind == "none":
        raise SamUnavailable("SAM Audio is disabled (backend = none): ukulele and the acoustic/electric split "
                             "need a SAM backend (remote GPU service, torch on CUDA, or mlx on Apple Silicon).")
    raise ValueError(f"unknown SAM backend {kind!r}; choose one of {SAM_BACKENDS}")


def model_targets(cfg: AppConfig, name: str) -> list[str]:
    """Targets a configured model offers, without loading it."""
    spec = cfg.model(name)
    kind = spec["kind"]
    if kind == "msst":
        return sorted(set(spec["stems"].values()))
    if kind == "sam":
        return sorted(spec["prompts"])
    if kind == "ensemble":
        return [spec["target"]]
    if kind == "fake":
        return sorted(spec["bands"])
    raise ValueError(f"model {name}: unknown kind {kind!r}")


class Registry:
    """Builds and caches separators. `fake=True` swaps every real model for a weight-free stand-in."""

    def __init__(self, cfg: AppConfig, *, fake: bool = False, sam_backend: str | None = None,
                 device: str | None = None, sam_overrides: dict[str, Any] | None = None):
        self.cfg = cfg
        self.fake = fake
        self.sam_backend = "fake" if fake else sam_backend
        self.device = device
        self.sam_overrides = sam_overrides or {}
        self._cache: dict[tuple[str, str], Separator] = {}

    def get(self, name: str, **sam_overrides: Any) -> Separator:
        key = (name, repr(sorted(sam_overrides.items())))
        if key not in self._cache:
            self._cache[key] = self._build(name, sam_overrides)
        return self._cache[key]

    def unload_all(self) -> None:
        for sep in self._cache.values():
            sep.unload()

    def _build(self, name: str, sam_overrides: dict[str, Any]) -> Separator:
        spec = self.cfg.model(name)
        kind = spec["kind"]
        if kind == "msst":
            if self.fake:
                target = next(iter(spec["stems"].values()))
                fake_name = FAKE_SUBSTITUTES["msst"].get(target)
                if not fake_name:
                    raise ValueError(f"no fake stand-in for target {target!r}")
                fake = self._build(fake_name, {})
                fake.name = f"{name}[fake]"
                return fake
            return MsstSeparator(
                name, model_type=spec["model_type"], config=self.cfg.path(spec["config"]),
                checkpoint=self.cfg.path(spec["checkpoint"]), stems=spec["stems"],
                device=self.device or spec.get("device", "auto"), use_tta=bool(spec.get("use_tta", False)),
                mps_limit_gb=float(self.cfg.raw.get("memory", {}).get("mps_limit_gb", 0)),
            )
        if kind == "ensemble":
            return EnsembleSeparator(
                name, members=[self.get(m) for m in spec["members"]], weights=list(spec["weights"]),
                target=spec["target"], sequential=bool(self.cfg.pipeline.get("unload_between_stages", True)),
            )
        if kind == "sam":
            merged = {**spec, **self.sam_overrides, **sam_overrides}
            return SamAudioSeparator(
                name, backend=make_sam_backend(merged, self.sam_backend), prompts=merged["prompts"],
                chunk_s=float(merged.get("chunk_s", 20.0)), overlap_s=float(merged.get("overlap_s", 2.0)),
                min_chunk_s=float(merged.get("min_chunk_s", 5.0)),
                output_mode=merged.get("output_mode", "mask"),
                reranking_candidates=int(merged.get("reranking_candidates", 1)),
                predict_spans=bool(merged.get("predict_spans", False)),
            )
        if kind == "fake":
            return FakeSeparator(name, bands={k: tuple(v) for k, v in spec["bands"].items()})
        raise ValueError(f"model {name}: unknown kind {kind!r}")
