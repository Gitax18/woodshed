"""Eval sets: a small canonical folder per song, prepared once from a raw source, then evaluated anywhere.

    <set>/<song>/mix.flac            the input (24-bit FLAC, 44.1 kHz stereo)
    <set>/<song>/<target>.flac       references that are present: guitar, electric_guitar, acoustic_guitar, ukulele
    <set>/<song>/track.json          {"format": "gi-evalset", "version": 1, "refs": {target: present|absent|unknown}, ...}

"absent" means the song is known not to contain that target (its reference is silence, so only leakage is
scored); "unknown" means it can't be scored at all. `rest` is never stored: it is mix − guitar − ukulele,
exactly the pipeline's own definition.

Sources:
- MoisesDB (`prepare_moisesdb`): <root>/[<provider>/]<uuid>/data.json + <stemName>/<track id>.<ext>.
  Guitar track types are mapped to electric/acoustic; ukulele only exists inside the mixed "other plucked"
  type (banjo, mandolin, ukulele, harp), so a song with that stem has ukulele "unknown", otherwise "absent".
- Your own recordings (`prepare_mine`): <root>/<song>/{guitar|electric_guitar|acoustic_guitar|ukulele|backing}.<ext>
  (+ optional levels.toml), mixed at a fixed level. See eval/testset/README.md.
"""

from __future__ import annotations

import json
import logging
import math
import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.io import decode, write_wav
from .metrics import level_db

log = logging.getLogger(__name__)

SET_FORMAT, SET_VERSION = "gi-evalset", 1
SR = 44100
GUITAR, ELECTRIC, ACOUSTIC, UKULELE, REST = "guitar", "electric_guitar", "acoustic_guitar", "ukulele", "rest"
REF_TARGETS = (GUITAR, ELECTRIC, ACOUSTIC, UKULELE)
PRESENT, ABSENT, UNKNOWN = "present", "absent", "unknown"
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aif", ".aiff", ".ogg"}
MINE_PARTS = (GUITAR, ELECTRIC, ACOUSTIC, UKULELE, "backing")
PEAK_CEILING = 10 ** (-1 / 20)      # −1 dBFS
MINE_RMS_DB = -20.0


class EvalSetError(ValueError):
    pass


# ------------------------------------------------------------------------------------------ loading
@dataclass
class EvalTrack:
    name: str
    dir: Path
    meta: dict[str, Any]

    @property
    def refs_status(self) -> dict[str, str]:
        return self.meta["refs"]

    def status(self, target: str) -> str:
        if target == REST:
            # mix − guitar − ukulele; with ukulele unknown it is only scorable for systems that don't
            # separate ukulele (their rest keeps it too). The ukulele systems skip such songs.
            return PRESENT
        return self.refs_status.get(target, UNKNOWN)

    def load(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """(mix, refs). refs holds every scorable target: present ones from disk, absent ones as zeros,
        and `rest` = mix − guitar − ukulele (ukulele counted as 0 when it is unknown)."""
        mix = decode(self.dir / "mix.flac", SR)
        refs: dict[str, np.ndarray] = {}
        for t in REF_TARGETS:
            st = self.status(t)
            if st == PRESENT:
                refs[t] = _fit(decode(self.dir / f"{t}.flac", SR), mix.shape[1])
            elif st == ABSENT:
                refs[t] = np.zeros_like(mix)
        rest = mix - refs.get(GUITAR, 0) - refs.get(UKULELE, 0)
        refs[REST] = np.asarray(rest, dtype=np.float32)
        return mix, refs

    @property
    def duration_s(self) -> float:
        return float(self.meta.get("duration_s", 0.0))


def load_set(path: str | Path) -> list[EvalTrack]:
    root = Path(path)
    if not root.is_dir():
        raise EvalSetError(f"eval set not found: {root}")
    tracks = []
    for meta_path in sorted(root.glob("*/track.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("format") != SET_FORMAT or int(meta.get("version", 0)) > SET_VERSION:
            raise EvalSetError(f"{meta_path}: not a {SET_FORMAT} v{SET_VERSION} track")
        tracks.append(EvalTrack(meta_path.parent.name, meta_path.parent, meta))
    if not tracks:
        raise EvalSetError(f"{root} holds no songs (expected <song>/track.json; run `prepare` first)")
    return tracks


def _fit(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape[1] >= n:
        return a[:, :n]
    return np.pad(a, ((0, 0), (0, n - a.shape[1])))


def _sum_padded(parts: Iterable[np.ndarray]) -> np.ndarray | None:
    parts = list(parts)
    if not parts:
        return None
    n = max(p.shape[1] for p in parts)
    out = np.zeros((2, n), dtype=np.float64)
    for p in parts:
        out[:, :p.shape[1]] += p
    return out


# ------------------------------------------------------------------------------------------ writing
@dataclass
class PreparedSong:
    name: str
    mix: np.ndarray
    refs: dict[str, np.ndarray | None]          # target -> audio (present), zeros/None (absent), missing = unknown
    status: dict[str, str]
    info: dict[str, Any] = field(default_factory=dict)


def choose_excerpt(focus: list[np.ndarray], length: int, sr: int = SR, hop_s: float = 0.5) -> int:
    """Start sample of the `length`-sample window where the quietest of the `focus` signals is loudest."""
    n = focus[0].shape[1]
    if length >= n:
        return 0
    hop = max(1, int(hop_s * sr))
    energies = []
    for sig in focus:
        e = np.sum(np.asarray(sig, dtype=np.float64) ** 2, axis=0)
        energies.append(np.concatenate([[0.0], np.cumsum(e)]))
    best, best_start = -1.0, 0
    for start in range(0, n - length + 1, hop):
        val = min(float(c[start + length] - c[start]) for c in energies)
        if val > best:
            best, best_start = val, start
    return best_start


def level_gain(mix: np.ndarray, target_rms_db: float | None, ceiling: float = PEAK_CEILING) -> float:
    """Linear gain that brings the mix to `target_rms_db` (if given) without its peak exceeding `ceiling`."""
    gain = 1.0
    if target_rms_db is not None:
        cur = level_db(mix)
        if math.isfinite(cur) and cur > -120:
            gain = 10 ** ((target_rms_db - cur) / 20)
    peak = float(np.max(np.abs(mix))) * gain if mix.size else 0.0
    if peak > ceiling:
        gain *= ceiling / peak
    return gain


def write_song(dest: Path, song: PreparedSong, *, excerpt_s: float | None, target_rms_db: float | None,
               source: str) -> dict[str, Any]:
    mix = song.mix
    n = mix.shape[1]
    start = 0
    if excerpt_s:
        length = int(excerpt_s * SR)
        # where the quietest of the scored parts is loudest: both split halves if present, else guitar/ukulele
        names = [t for t in (ELECTRIC, ACOUSTIC) if song.status.get(t) == PRESENT]
        if len(names) < 2:
            names = [t for t in (GUITAR, UKULELE) if song.status.get(t) == PRESENT]
        focus = [song.refs[t] for t in names if song.refs.get(t) is not None] or [mix]
        start = choose_excerpt(focus, length)  # type: ignore[arg-type]
        n = min(length, mix.shape[1] - start)
    cut = slice(start, start + n)
    mix = np.asarray(mix[:, cut], dtype=np.float64)
    gain = level_gain(mix, target_rms_db)
    dest.mkdir(parents=True, exist_ok=True)
    write_wav(dest / "mix.flac", (mix * gain).astype(np.float32), SR)
    for t, st in song.status.items():
        if st == PRESENT:
            ref = np.asarray(song.refs[t][:, cut], dtype=np.float64) * gain  # type: ignore[index]
            write_wav(dest / f"{t}.flac", ref.astype(np.float32), SR)
    meta = {"format": SET_FORMAT, "version": SET_VERSION, "name": song.name, "source": source,
            "sample_rate": SR, "duration_s": round(n / SR, 3), "gain_db": round(20 * math.log10(gain), 2),
            "excerpt": {"start_s": round(start / SR, 2), "length_s": round(n / SR, 2)} if excerpt_s else None,
            "refs": {t: song.status.get(t, UNKNOWN) for t in REF_TARGETS}, **song.info}
    (dest / "track.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return s[:60] or "song"


# ------------------------------------------------------------------------------------------ MoisesDB
def _norm(s: str) -> str:
    return re.sub(r"[\s_]+", " ", str(s)).strip().lower()


def classify_guitar_type(track_type: str) -> str:
    """MoisesDB guitar track type -> electric | acoustic | ambiguous (lap steel / slide) | unknown."""
    t = _norm(track_type)
    if "steel" in t or "slide" in t:
        return "ambiguous"
    if "acoustic" in t:
        return "acoustic"
    if "electric" in t:
        return "electric"
    return "unknown"


@dataclass
class MoisesSong:
    id: str
    dir: Path
    data: dict[str, Any]

    @property
    def title(self) -> str:
        artist, song = self.data.get("artist", ""), self.data.get("song", "untitled")
        return f"{artist} - {song}" if artist else str(song)

    def stems(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for stem in self.data.get("stems", []):
            out.setdefault(_norm(stem.get("stemName", "")).replace(" ", "_"), []).extend(stem.get("tracks", []))
        return out

    def guitar_kinds(self) -> list[str]:
        return sorted({classify_guitar_type(t.get("trackType", "")) for t in self.stems().get("guitar", [])})

    def stem_dir_name(self, stem_key: str) -> str:
        for stem in self.data.get("stems", []):
            if _norm(stem.get("stemName", "")).replace(" ", "_") == stem_key:
                return str(stem["stemName"])
        return stem_key

    def track_path(self, stem_key: str, track: dict[str, Any]) -> Path:
        folder = self.dir / self.stem_dir_name(stem_key)
        tid, ext = str(track.get("id", "")), str(track.get("extension", "wav")).lstrip(".")
        p = folder / f"{tid}.{ext}"
        if p.is_file():
            return p
        hits = sorted(folder.glob(f"{tid}.*"))
        if hits:
            return hits[0]
        raise EvalSetError(f"{self.id}: missing audio file for {stem_key} track {tid} (looked in {folder})")


def find_moisesdb(root: str | Path) -> list[MoisesSong]:
    root = Path(root).expanduser()
    paths = sorted(set(root.glob("*/data.json")) | set(root.glob("*/*/data.json")) | set(root.glob("data.json")))
    songs = []
    for p in paths:
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log.warning("skipping %s: %s", p, exc)
            continue
        if isinstance(data, dict) and "stems" in data:
            songs.append(MoisesSong(p.parent.name, p.parent, data))
    if not songs:
        raise EvalSetError(f"no MoisesDB songs under {root} (expected <uuid>/data.json, possibly inside "
                           "a provider folder such as moisesdb_v0.1/)")
    return songs


def moisesdb_candidates(songs: list[MoisesSong]) -> list[dict[str, Any]]:
    rows = []
    for s in songs:
        stems = s.stems()
        if "guitar" not in stems:
            continue
        kinds = s.guitar_kinds()
        rows.append({"id": s.id, "title": s.title, "genre": s.data.get("genre", ""), "guitar_types": kinds,
                     "split": {"electric", "acoustic"} <= set(kinds) and not ({"ambiguous", "unknown"} & set(kinds)),
                     "other_plucked": "other_plucked" in stems,
                     "bleed": any(t.get("has_bleed") for t in stems["guitar"])})
    return rows


def select_moisesdb(songs: list[MoisesSong], *, limit: int = 10, ids: list[str] | None = None) -> list[MoisesSong]:
    by_id = {s.id: s for s in songs}
    if ids:
        missing = [i for i in ids if i not in by_id]
        if missing:
            raise EvalSetError(f"song ids not found: {', '.join(missing)}")
        return [by_id[i] for i in ids]
    cands = moisesdb_candidates(songs)
    # songs with both electric and acoustic first (they score the split), then guitar songs without bleed
    cands.sort(key=lambda r: (not r["split"], r["bleed"], r["id"]))
    return [by_id[r["id"]] for r in cands[:limit]]


def load_moisesdb_song(song: MoisesSong) -> PreparedSong:
    stems = song.stems()
    all_tracks: list[np.ndarray] = []
    parts: dict[str, list[np.ndarray]] = {"guitar": [], "electric": [], "acoustic": []}
    kinds: set[str] = set()
    for stem_key, tracks in stems.items():
        for tr in tracks:
            audio = decode(song.track_path(stem_key, tr), SR)
            all_tracks.append(audio)
            if stem_key == "guitar":
                kind = classify_guitar_type(tr.get("trackType", ""))
                kinds.add(kind)
                if kind == "unknown":
                    log.warning("%s: unrecognised guitar track type %r (counted as guitar, split not scored)",
                                song.id, tr.get("trackType"))
                parts["guitar"].append(audio)
                if kind in ("electric", "acoustic"):
                    parts[kind].append(audio)
    mix = _sum_padded(all_tracks)
    if mix is None:
        raise EvalSetError(f"{song.id}: no audio tracks")
    n = mix.shape[1]

    def full(xs: list[np.ndarray]) -> np.ndarray:
        s = _sum_padded(xs)
        return np.zeros_like(mix) if s is None else _fit(s, n)

    status = {GUITAR: PRESENT if parts["guitar"] else ABSENT}
    refs: dict[str, np.ndarray | None] = {GUITAR: full(parts["guitar"])}
    split_known = bool(parts["guitar"]) and not ({"ambiguous", "unknown"} & kinds)
    for kind, target in (("electric", ELECTRIC), ("acoustic", ACOUSTIC)):
        if not parts["guitar"]:
            status[target] = ABSENT
        elif split_known:
            status[target] = PRESENT if parts[kind] else ABSENT
        else:
            status[target] = UNKNOWN
        if status[target] == PRESENT:
            refs[target] = full(parts[kind])
    status[UKULELE] = UNKNOWN if "other_plucked" in stems else ABSENT
    info = {"source_id": song.id, "title": song.title, "genre": song.data.get("genre", ""),
            "guitar_types": sorted(kinds), "has_bleed": any(t.get("has_bleed") for t in stems.get("guitar", [])),
            "license": "MoisesDB, CC BY-NC-SA 4.0 (non-commercial)"}
    return PreparedSong(_slug(song.title) + "-" + song.id[:8], mix, refs, status, info)


def prepare_moisesdb(root: str | Path, out: str | Path, *, limit: int = 10, ids: list[str] | None = None,
                     excerpt_s: float | None = None) -> list[dict[str, Any]]:
    chosen = select_moisesdb(find_moisesdb(root), limit=limit, ids=ids)
    if not chosen:
        raise EvalSetError("no MoisesDB song with a guitar stem found")
    metas = []
    for s in chosen:
        song = load_moisesdb_song(s)
        metas.append(write_song(Path(out) / song.name, song, excerpt_s=excerpt_s, target_rms_db=None,
                                source="moisesdb"))
        log.info("prepared %s", song.name)
    return metas


# ------------------------------------------------------------------------------------------ your recordings
def _mine_files(folder: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in AUDIO_EXT or p.name.startswith("."):
            continue
        if p.stem not in MINE_PARTS:
            raise EvalSetError(f"{p}: unknown stem name {p.stem!r}; use one of {', '.join(MINE_PARTS)} "
                               "(put every other instrument into backing)")
        if p.stem in files:
            raise EvalSetError(f"{folder}: two files for {p.stem!r}")
        files[p.stem] = p
    return files


def load_mine_song(folder: Path) -> PreparedSong:
    files = _mine_files(folder)
    if not any(k in files for k in (GUITAR, ELECTRIC, ACOUSTIC, UKULELE)):
        raise EvalSetError(f"{folder}: needs at least one of guitar, electric_guitar, acoustic_guitar, ukulele")
    if GUITAR in files and (ELECTRIC in files or ACOUSTIC in files):
        raise EvalSetError(f"{folder}: give either guitar or electric_guitar/acoustic_guitar, not both")
    levels: dict[str, float] = {}
    if (folder / "levels.toml").is_file():
        levels = {k: float(v) for k, v in tomllib.loads((folder / "levels.toml").read_text()).items()}
        unknown = set(levels) - set(MINE_PARTS)
        if unknown:
            raise EvalSetError(f"{folder}/levels.toml: unknown names {sorted(unknown)}")
    audio = {k: decode(p, SR) * (10 ** (levels.get(k, 0.0) / 20)) for k, p in files.items()}
    lengths = {k: a.shape[1] for k, a in audio.items()}
    if max(lengths.values()) - min(lengths.values()) > SR:
        log.warning("%s: stem lengths differ by more than 1 s (%s); shorter ones are padded with silence",
                    folder.name, {k: round(v / SR, 1) for k, v in lengths.items()})
    n = max(lengths.values())
    audio = {k: _fit(a, n).astype(np.float64) for k, a in audio.items()}
    mix = sum(audio.values())
    refs: dict[str, np.ndarray | None] = {}
    status: dict[str, str] = {}
    if ELECTRIC in audio or ACOUSTIC in audio:
        for t in (ELECTRIC, ACOUSTIC):
            status[t] = PRESENT if t in audio else ABSENT
            if t in audio:
                refs[t] = audio[t]
        refs[GUITAR] = audio.get(ELECTRIC, 0) + audio.get(ACOUSTIC, 0)
        status[GUITAR] = PRESENT
    elif GUITAR in audio:
        refs[GUITAR], status[GUITAR] = audio[GUITAR], PRESENT
        status[ELECTRIC] = status[ACOUSTIC] = UNKNOWN
    else:
        status[GUITAR] = status[ELECTRIC] = status[ACOUSTIC] = ABSENT
    status[UKULELE] = PRESENT if UKULELE in audio else ABSENT
    if UKULELE in audio:
        refs[UKULELE] = audio[UKULELE]
    info = {"source_id": folder.name, "title": folder.name, "levels_db": levels, "files": sorted(files)}
    return PreparedSong(_slug(folder.name), np.asarray(mix), refs, status, info)


def prepare_mine(root: str | Path, out: str | Path, *, excerpt_s: float | None = None,
                 target_rms_db: float = MINE_RMS_DB) -> list[dict[str, Any]]:
    root = Path(root).expanduser()
    folders = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")] if root.is_dir() else []
    if not folders:
        raise EvalSetError(f"no song folders under {root} (see eval/testset/README.md)")
    metas = []
    for folder in folders:
        song = load_mine_song(folder)
        metas.append(write_song(Path(out) / song.name, song, excerpt_s=excerpt_s, target_rms_db=target_rms_db,
                                source="mine"))
    return metas
