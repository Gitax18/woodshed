"""Run systems over an eval set and write resumable results.

    <out>/results.jsonl   one line per (song, system, tag): status, time, RTF, peak memory, and the scores of
                          every target ({target: {sdr, si_sdr, seg_sdr, ref_db, est_db, leak_db, ref}})
    <out>/hq_grid.jsonl   one line per song: the HQ weight grid (see hq.py)
    <out>/sessions.jsonl  one line per invocation: arguments, profile, device, versions, git commit, weight hashes
    <out>/stems/...       estimates as WAV, with --save-stems

Songs run one after another and, within a song, systems in the order given, so the HQ grid is computed
from RoFormer's and Demucs's estimates while they are still in memory. Lines are appended and flushed as
soon as they exist: a Colab disconnect loses at most the system that was running. Re-running with the same
`out` skips every (song, system, tag) whose line says ok or skipped.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..audio.io import write_wav
from ..config import REPO_ROOT, AppConfig
from ..profiling import PeakMemory, Timer
from ..separators import Registry, SamUnavailable
from . import hq
from .metrics import score
from .sets import GUITAR, SR, EvalTrack, load_set
from .systems import System, run_system, scored_targets

log = logging.getLogger(__name__)
OK, SKIPPED, ERROR = "ok", "skipped", "error"
GRID_PAIR = ("roformer", "demucs")


@dataclass
class EvalOptions:
    set_dir: Path
    out: Path
    systems: list[System]
    tag: str = ""                               # e.g. "output_mode=raw" when SAM settings are overridden
    songs: list[str] | None = None              # subset of song folder names
    save_stems: bool = False
    grid: bool = True
    argv: list[str] = field(default_factory=list)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("%s: ignoring a damaged line (an interrupted write?)", path)
    return rows


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()


def done_keys(out: Path) -> set[tuple[str, str, str]]:
    return {(r["song"], r["system"], r.get("tag", "")) for r in _read_jsonl(out / "results.jsonl")
            if r.get("status") in (OK, SKIPPED)}


def grid_done(out: Path) -> set[str]:
    return {r["song"] for r in _read_jsonl(out / "hq_grid.jsonl")}


def environment(cfg: AppConfig, registry: Registry) -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform(),
                           "machine": platform.machine(), "profile": cfg.profile, "fake": registry.fake,
                           "device_override": registry.device, "sam_backend": registry.sam_backend}
    try:
        import torch  # deferred: heavy

        env["torch"] = torch.__version__
        if torch.cuda.is_available():
            env["cuda_device"] = torch.cuda.get_device_name(0)
        env["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except ImportError:
        env["torch"] = None
    try:
        env["git_commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                                           capture_output=True, text=True, check=False).stdout.strip() or None
    except OSError:
        env["git_commit"] = None
    manifest = REPO_ROOT / "models" / "manifest.json"
    if manifest.is_file():
        try:
            env["weights"] = json.loads(manifest.read_text())
        except json.JSONDecodeError:
            env["weights"] = "unreadable"
    return env


def _round_mem(report: Any) -> dict[str, Any]:
    return report.to_dict()


def run_eval(opts: EvalOptions, cfg: AppConfig, registry: Registry,
             on_event: Callable[[str], None] | None = None) -> dict[str, int]:
    say = on_event or (lambda msg: log.info("%s", msg))
    tracks = load_set(opts.set_dir)
    if opts.songs:
        wanted = set(opts.songs)
        tracks = [t for t in tracks if t.name in wanted]
        missing = wanted - {t.name for t in tracks}
        if missing:
            raise ValueError(f"songs not in the set: {', '.join(sorted(missing))}")
    opts.out.mkdir(parents=True, exist_ok=True)
    _append(opts.out / "sessions.jsonl", {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": opts.argv, "set": str(opts.set_dir),
        "set_name": opts.set_dir.name, "songs": [t.name for t in tracks], "systems": [s.name for s in opts.systems],
        "tag": opts.tag, "env": environment(cfg, registry)})
    done = done_keys(opts.out)
    grids = grid_done(opts.out)
    names = [s.name for s in opts.systems]
    want_grid = opts.grid and all(n in names for n in GRID_PAIR)
    disabled: dict[str, str] = {}
    counts = {OK: 0, SKIPPED: 0, ERROR: 0, "resumed": 0}

    for ti, track in enumerate(tracks, 1):
        pending = [s for s in opts.systems if (track.name, s.name, opts.tag) not in done]
        need_grid = want_grid and track.name not in grids and track.status(GUITAR) == "present"
        if not pending and not need_grid:
            counts["resumed"] += len(opts.systems)
            continue
        say(f"[{ti}/{len(tracks)}] {track.name} ({track.duration_s:.0f} s)")
        mix, refs = track.load()
        guitar_estimates: dict[str, np.ndarray] = {}
        for system in opts.systems:
            key = (track.name, system.name, opts.tag)
            if key in done:
                counts["resumed"] += 1
                continue
            row = _run_one(system, track, mix, refs, cfg, registry, opts, disabled, guitar_estimates, say)
            counts[row["status"]] += 1
            _append(opts.out / "results.jsonl", row)
        if need_grid:
            try:
                for name in GRID_PAIR:
                    if name not in guitar_estimates:   # finished in an earlier session: recompute, don't re-score
                        say(f"  recomputing {name} for the HQ grid")
                        est, _ = run_system(_system(opts, name), mix, refs, registry, cfg)
                        guitar_estimates[name] = est[GUITAR]
            except Exception as exc:  # noqa: BLE001
                say(f"  HQ grid skipped for this song: {type(exc).__name__}: {exc}")
                continue
            rows = hq.grid_rows(track.name, guitar_estimates["roformer"], guitar_estimates["demucs"], refs[GUITAR],
                                mix, SR, weights=sorted({*hq.GRID, _current_w(cfg)}))
            _append(opts.out / "hq_grid.jsonl", {"song": track.name, "rows": rows})
    registry.unload_all()
    return counts


def _system(opts: EvalOptions, name: str) -> System:
    return next(s for s in opts.systems if s.name == name)


def _current_w(cfg: AppConfig) -> float:
    try:
        spec = cfg.model(cfg.pipeline.get("hq_model") or "hq_guitar")
        return hq.config_weight(list(spec["weights"]))
    except (KeyError, ValueError):
        return 0.5


def _run_one(system: System, track: EvalTrack, mix: np.ndarray, refs: dict[str, np.ndarray], cfg: AppConfig,
             registry: Registry, opts: EvalOptions, disabled: dict[str, str],
             guitar_estimates: dict[str, np.ndarray], say: Callable[[str], None]) -> dict[str, Any]:
    base = {"song": track.name, "system": system.name, "tag": opts.tag, "group": system.group,
            "set": opts.set_dir.name, "source": track.meta.get("source"), "audio_s": track.duration_s}
    if not system.applies_to(track):
        return base | {"status": SKIPPED, "reason": "the song lacks the references this system needs"}
    if system.name in disabled:
        return base | {"status": ERROR, "error": disabled[system.name]}
    say(f"  {system.name}{f' [{opts.tag}]' if opts.tag else ''} ...")
    try:
        with PeakMemory() as mem, Timer() as timer:
            estimates, extra = run_system(system, mix, refs, registry, cfg)
    except SamUnavailable as exc:
        disabled[system.name] = str(exc)
        say(f"  {system.name}: SAM unavailable, skipping it for every song: {exc}")
        return base | {"status": ERROR, "error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - one failing system must not stop the evaluation
        log.debug("system %s failed", system.name, exc_info=True)
        say(f"  {system.name} failed: {type(exc).__name__}: {exc}")
        return base | {"status": ERROR, "error": f"{type(exc).__name__}: {exc}",
                       "traceback": traceback.format_exc(limit=6)}
    if system.name in GRID_PAIR and GUITAR in estimates:
        guitar_estimates[system.name] = estimates[GUITAR]
    scores = {}
    for t in scored_targets(system, track, estimates):
        scores[t] = score(refs[t], estimates[t], mix, SR) | {"ref": track.status(t)}
        if opts.save_stems:
            label = system.name + (f"[{opts.tag}]" if opts.tag else "")
            write_wav(opts.out / "stems" / track.name / label / f"{t}.wav", estimates[t], SR, subtype="FLOAT")
    seconds = timer.seconds if system.custom != "mix" else 0.0
    row = base | {"status": OK, "seconds": round(seconds, 3),
                  "rtf": round(seconds / track.duration_s, 4) if track.duration_s else None,
                  "memory": _round_mem(mem.report), "scores": scores, **extra}
    say(f"    {seconds:6.1f} s  " + "  ".join(_brief(t, v) for t, v in scores.items()))
    return row


def _brief(target: str, s: dict[str, Any]) -> str:
    if s.get("sdr") is not None:
        return f"{target} {s['sdr']:+.2f} dB"
    return f"{target} leak {s.get('leak_db')} dB"
