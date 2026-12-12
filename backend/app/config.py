"""Load config.toml (model registry + pipeline defaults), optionally with a profile overlay.

A profile is a second TOML file, `config.<profile>.toml` next to the base file, deep-merged over it
(tables merge key by key; any other value, lists included, is replaced). `config.colab.toml` is the
profile for the Google Colab free tier. Choose one with `load_config(profile=...)` or $GI_PROFILE.
Environment references are expanded after the merge.
"""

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


def deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Return base with overlay merged in: nested tables merge, every other value is replaced."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def profile_path(base: Path, profile: str) -> Path:
    """`colab` -> <dir of base>/config.colab.toml; a value ending in .toml is used as a path."""
    if profile.endswith(".toml"):
        return Path(profile).expanduser().resolve()
    return base.parent / f"config.{profile}.toml"


@dataclass(frozen=True)
class AppConfig:
    raw: dict[str, Any]
    root: Path
    profile: str | None = None

    @property
    def sample_rate(self) -> int:
        return int(self.raw.get("audio", {}).get("sample_rate", 44100))

    @property
    def models(self) -> dict[str, dict[str, Any]]:
        return self.raw.get("models", {})

    @property
    def pipeline(self) -> dict[str, Any]:
        return self.raw.get("pipeline", {})

    @property
    def guitar_only(self) -> bool:
        return bool(self.pipeline.get("guitar_only", False))

    @property
    def active_models(self) -> dict[str, dict[str, Any]]:
        """The models this config can use: all of them, or only the guitar model in guitar-only mode."""
        if not self.guitar_only:
            return self.models
        name = self.pipeline["guitar_model"]
        return {name: self.model(name)}

    def model(self, name: str) -> dict[str, Any]:
        try:
            return self.models[name]
        except KeyError:
            known = ", ".join(sorted(self.models)) or "(none)"
            raise KeyError(f"Unknown model {name!r} in config; known models: {known}") from None

    def path(self, p: str | os.PathLike[str]) -> Path:
        path = Path(p).expanduser()
        return path if path.is_absolute() else self.root / path


def load_config(path: str | os.PathLike[str] | None = None, profile: str | None = None) -> AppConfig:
    """Read config.toml. Path order: argument, $GI_CONFIG, <repo>/config.toml.
    Profile order: argument, $GI_PROFILE, none."""
    cfg_path = Path(path or os.environ.get("GI_CONFIG") or REPO_ROOT / "config.toml").resolve()
    with cfg_path.open("rb") as fh:
        raw = tomllib.load(fh)
    profile = profile or os.environ.get("GI_PROFILE") or None
    if profile:
        overlay_path = profile_path(cfg_path, profile)
        if not overlay_path.is_file():
            known = sorted(p.name.split(".")[1] for p in cfg_path.parent.glob("config.*.toml"))
            raise FileNotFoundError(f"profile {profile!r}: {overlay_path} not found; "
                                    f"available profiles: {', '.join(known) or '(none)'}")
        with overlay_path.open("rb") as fh:
            raw = deep_merge(raw, tomllib.load(fh))
    return AppConfig(raw=_expand_env(raw), root=cfg_path.parent, profile=profile)
