"""Split a mix into the guitar and the rest of the mix. guitar + rest == mix, exactly."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .separators import OTHER, Separator

GUITAR, REST = "guitar", "rest"


def run_pipeline(mix: np.ndarray, separator: Separator,
                 progress: Callable[[float], None] = lambda _: None) -> dict[str, np.ndarray]:
    """(2, N) in, {"guitar": (2, N), "rest": (2, N)} out. The model is unloaded afterwards to free memory."""
    try:
        out = separator.separate(mix, {GUITAR}, progress=progress)
    finally:
        separator.unload()
    return {GUITAR: out[GUITAR], REST: out[OTHER]}
