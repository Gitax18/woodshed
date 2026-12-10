"""Synthetic raw sources with known stems, for tests and `make eval-fake` (plumbing checks, not quality).

- `write_fake_moisesdb`: a MoisesDB-shaped tree (provider/<uuid>/data.json + <stemName>/<id>.wav), with the
  track type strings of the moisesdb library's taxonomy, covering: electric + acoustic, electric only,
  lap steel (split unscorable), an "other plucked" stem (ukulele unknown), and a song without guitar.
- `write_fake_mine`: your-recordings layout: split parts, guitar + ukulele (+ levels.toml), ukulele only.
The instruments are simple tones and noise in different bands, so the band-pass stand-in models get
partly-right answers and every metric has a finite value.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np

from ..audio.io import write_wav

SR = 44100


def _notes(rng: np.random.Generator, n: int, lo: float, hi: float, harmonics: int, note_s: float,
           decay: float) -> np.ndarray:
    t = np.arange(int(note_s * SR)) / SR
    env = np.exp(-t * decay)
    out = np.zeros(n)
    for start in range(0, n, len(t)):
        f0 = rng.uniform(lo, hi)
        note = sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, harmonics + 1))
        seg = (note * env)[: n - start]
        out[start:start + len(seg)] += seg
    return out


def instrument(kind: str, seconds: float, seed: int) -> np.ndarray:
    """(2, N) float32 test signal for an instrument family."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    if kind == "electric":
        x = np.tanh(2.5 * _notes(rng, n, 330, 660, 6, 0.5, 2.0))
    elif kind == "acoustic":
        x = _notes(rng, n, 110, 260, 4, 0.75, 3.0)
    elif kind == "ukulele":
        x = _notes(rng, n, 390, 880, 3, 0.25, 8.0)
    elif kind == "bass":
        x = _notes(rng, n, 41, 82, 2, 1.0, 1.0)
    elif kind == "vocals":
        t = np.arange(n) / SR
        x = np.sin(2 * np.pi * (520 + 30 * np.sin(2 * np.pi * 5 * t)) * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * t))
    elif kind == "drums":
        x = rng.standard_normal(n) * np.tile(np.exp(-np.arange(SR // 4) / 400), n // (SR // 4) + 1)[:n]
        x = np.diff(x, prepend=0.0)               # crude high-pass: hats and snare noise
    else:
        raise ValueError(kind)
    pan = rng.uniform(0.3, 0.7)
    stereo = np.stack([x * (1 - pan), x * pan]) / max(np.max(np.abs(x)), 1e-9) * 0.25
    return stereo.astype(np.float32)


# (stemName, trackType, instrument kind) per song
MOISES_SONGS = [
    ("Electric and acoustic", "rock", [("guitar", "clean electric guitar", "electric"),
                                       ("guitar", "acoustic guitar", "acoustic"), ("bass", "bass guitar", "bass"),
                                       ("drums", "drum machine", "drums"), ("vocals", "lead female singer", "vocals")]),
    ("Distorted only", "rock", [("guitar", "distorted electric guitar", "electric"), ("bass", "bass guitar", "bass"),
                                ("drums", "kick drum", "drums")]),
    ("Slide", "blues", [("guitar", "lap steel guitar or slide guitar", "electric"),
                        ("guitar", "acoustic guitar", "acoustic"), ("vocals", "lead male singer", "vocals")]),
    ("Plucked", "folk", [("guitar", "acoustic guitar", "acoustic"),
                         ("other_plucked", "banjo, mandolin, ukulele, harp etc", "ukulele"),
                         ("vocals", "lead male singer", "vocals")]),
    ("No guitar", "pop", [("bass", "bass synthesizer (moog etc)", "bass"), ("drums", "drum machine", "drums"),
                          ("vocals", "lead female singer", "vocals")]),
]


def write_fake_moisesdb(root: str | Path, seconds: float = 8.0, provider: str = "moisesdb_v0.1") -> list[str]:
    root = Path(root) / provider
    ids = []
    for i, (title, genre, tracks) in enumerate(MOISES_SONGS):
        sid = str(uuid.UUID(int=1000 + i))
        song_dir = root / sid
        stems: dict[str, list[dict]] = {}
        for j, (stem, ttype, kind) in enumerate(tracks):
            tid = str(uuid.UUID(int=100_000 + 100 * i + j))
            audio = instrument(kind, seconds, seed=100 * i + j)
            if j == 0:
                audio = audio[:1]                     # one mono file, like some real multitracks
            write_wav(song_dir / stem / f"{tid}.wav", audio, SR)
            stems.setdefault(stem, []).append({"id": tid, "extension": "wav", "trackType": ttype,
                                               "has_bleed": False})
        data = {"song": title, "artist": "Synthetic", "genre": genre,
                "stems": [{"stemName": k, "id": str(uuid.UUID(int=5000 + i)), "tracks": v} for k, v in stems.items()]}
        song_dir.mkdir(parents=True, exist_ok=True)
        (song_dir / "data.json").write_text(json.dumps(data, indent=2))
        ids.append(sid)
    return ids


MINE_SONGS = {
    "band-split": {"electric_guitar": "electric", "acoustic_guitar": "acoustic", "backing": "drums"},
    "strum-and-uke": {"guitar": "acoustic", "ukulele": "ukulele", "backing": "vocals"},
    "uke-solo": {"ukulele": "ukulele", "backing": "bass"},
}


def write_fake_mine(root: str | Path, seconds: float = 8.0) -> list[str]:
    root = Path(root)
    for i, (song, parts) in enumerate(MINE_SONGS.items()):
        for j, (name, kind) in enumerate(parts.items()):
            write_wav(root / song / f"{name}.wav", instrument(kind, seconds, seed=900 + 10 * i + j), SR)
        if song == "strum-and-uke":
            (root / song / "levels.toml").write_text("ukulele = -3.0\nbacking = 2.0\n")
    return list(MINE_SONGS)
