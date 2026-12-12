"""Chord names for a job's guitar stem. The worker runs `analyze`; the API only reads the saved result.

Model: Music X Lab's large-vocabulary chord recogniser (ISMIR 2019), as packaged by lv-chordia: five small
CNN+LSTM networks, on the CPU. Optional (the `chords` extra); importing this package imports neither it
nor torch.
"""

from __future__ import annotations

import json
import os
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

FORMAT = "guitar-isolator-chords"
VERSION = 1   # raise when the analysis changes, so saved results are computed again
MODEL = "lv-chordia 1.1.0"


def available(*, fake: bool) -> bool:
    return fake or find_spec("lv_chordia") is not None


def analyze(stem: Path, *, fake: bool) -> dict[str, Any]:
    """Chords of one stem file, as the JSON that is saved and served."""
    started = time.monotonic()
    if fake:
        from .fake import analyze_fake as run
    else:
        from .recognizer import analyze_stem as run
    duration, segments = run(Path(stem))
    return {"format": FORMAT, "version": VERSION, "model": "stand-in" if fake else MODEL, "fake": fake,
            "duration_s": round(duration, 2), "elapsed_s": round(time.monotonic() - started, 2),
            "segments": segments}


def save(result: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":")))
    os.replace(tmp, path)


def load(path: Path) -> dict[str, Any] | None:
    """The saved result, or None if there is none that this version can use."""
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(result, dict) or result.get("format") != FORMAT or result.get("version") != VERSION:
        return None
    return result
