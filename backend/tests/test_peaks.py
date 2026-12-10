from __future__ import annotations

import json
import math

import numpy as np
from app.audio import peaks


def test_shape_and_range():
    sr = 44100
    audio = np.zeros((2, sr * 2 + 123), dtype=np.float32)
    audio[0, :sr] = 0.5
    audio[1, sr:] = -2.0      # clipped stems still give peaks in [0, 1]
    doc = peaks.compute(audio, sr)
    data = doc["peaks"][0]
    assert doc["version"] == 1 and doc["samples_per_peak"] == 441
    assert len(data) == math.ceil(audio.shape[1] / 441)
    assert doc["duration"] == round(audio.shape[1] / sr, 3)
    assert min(data) >= 0.0 and max(data) <= 1.0
    assert data[0] == 0.5 and data[150] == 1.0


def test_silence_and_mono(tmp_path):
    doc = peaks.compute(np.zeros(1000, dtype=np.float32), 1000, per_second=10)
    assert doc["peaks"] == [[0.0] * 10]
    path = peaks.write(tmp_path / "a" / "x.peaks.json", np.zeros((2, 50)), 100, per_second=1)
    assert json.loads(path.read_text())["peaks"] == [[0.0]]
