"""Build separators by name from config.toml."""

from __future__ import annotations

from ..config import AppConfig
from .base import Separator
from .fake import FakeSeparator
from .msst import MsstSeparator


class Registry:
    """Builds and caches separators. `fake=True` swaps every real model for a weight-free stand-in."""

    def __init__(self, cfg: AppConfig, *, fake: bool = False, device: str | None = None):
        self.cfg = cfg
        self.fake = fake
        self.device = device
        self._cache: dict[str, Separator] = {}

    def get(self, name: str) -> Separator:
        if name not in self._cache:
            self._cache[name] = self._build(name)
        return self._cache[name]

    def unload_all(self) -> None:
        for sep in self._cache.values():
            sep.unload()

    def _build(self, name: str) -> Separator:
        spec = self.cfg.model(name)
        kind = spec["kind"]
        if kind == "msst":
            if self.fake:
                fake = self._build(f"fake_{next(iter(spec['stems'].values()))}")
                fake.name = f"{name}[fake]"
                return fake
            return MsstSeparator(
                name, model_type=spec["model_type"], config=self.cfg.path(spec["config"]),
                checkpoint=self.cfg.path(spec["checkpoint"]), stems=spec["stems"],
                device=self.device or spec.get("device", "auto"), use_tta=bool(spec.get("use_tta", False)),
                mps_limit_gb=float(self.cfg.raw.get("memory", {}).get("mps_limit_gb", 0)),
            )
        if kind == "fake":
            return FakeSeparator(name, bands={k: tuple(v) for k, v in spec["bands"].items()})
        raise ValueError(f"model {name}: unknown kind {kind!r}")
