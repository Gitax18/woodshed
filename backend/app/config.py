"""Load config.toml: the model registry and the app's settings."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AppConfig:
    raw: dict[str, Any]
    root: Path

    @property
    def sample_rate(self) -> int:
        return int(self.raw.get("audio", {}).get("sample_rate", 44100))

    @property
    def models(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("models", {})

    @property
    def guitar_model(self) -> str:
        return self.raw["pipeline"]["guitar_model"]

    def model(self, name: str) -> dict[str, Any]:
        try:
            return self.models[name]
        except KeyError:
            known = ", ".join(sorted(self.models)) or "(none)"
            raise KeyError(f"Unknown model {name!r} in config; known models: {known}") from None

    def path(self, p: str | os.PathLike[str]) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else self.root / path

    def missing_weights(self) -> list[str]:
        """Names of real models whose config or checkpoint file is not on disk."""
        return sorted(name for name, spec in self.models.items() if spec.get("kind") == "msst"
                      and not all(self.path(spec[k]).is_file() for k in ("config", "checkpoint")))


def load_config(path: str | os.PathLike[str] | None = None) -> AppConfig:
    """Read config.toml. Path order: argument, $GI_CONFIG, <repo>/config.toml."""
    cfg_path = Path(path or os.environ.get("GI_CONFIG") or REPO_ROOT / "config.toml").resolve()
    with cfg_path.open("rb") as fh:
        return AppConfig(raw=tomllib.load(fh), root=cfg_path.parent)
