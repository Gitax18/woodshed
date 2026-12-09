"""Load config.toml (model registry + pipeline defaults)."""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value: Any) -> Any:
    """Expand ${NAME} / ${NAME:-default} inside strings, recursively."""
    if isinstance(value, str):
        return _ENV_REF.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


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
    def pipeline(self) -> dict[str, Any]:
        return self.raw.get("pipeline", {})

    def model(self, name: str) -> dict[str, Any]:
        try:
            return self.models[name]
        except KeyError:
            known = ", ".join(sorted(self.models)) or "(none)"
            raise KeyError(f"Unknown model {name!r} in config; known models: {known}") from None

    def path(self, p: str | os.PathLike[str]) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else self.root / path


def load_config(path: str | os.PathLike[str] | None = None) -> AppConfig:
    """Read config.toml. Path order: argument, $GI_CONFIG, <repo>/config.toml."""
    cfg_path = Path(path or os.environ.get("GI_CONFIG") or REPO_ROOT / "config.toml").resolve()
    with cfg_path.open("rb") as fh:
        raw = tomllib.load(fh)
    return AppConfig(raw=_expand_env(raw), root=cfg_path.parent)
