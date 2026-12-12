"""M0 spike: run every model and variant on a few songs; save the stems, timings and peak memory.

    uv run python spike/run_models.py spike/songs/*.mp3                       # everything
    uv run python spike/run_models.py --runs local song.flac                  # RoFormer/Demucs only (no SAM)
    uv run python spike/run_models.py --runs sam --sam-backend mlx song.flac  # SAM via MLX on the Mac
    uv run python spike/run_models.py --runs sam --sam-backend torch ...      # SAM on a CUDA box
    uv run python spike/run_models.py --fake song.wav                         # plumbing check, no weights
    python spike/run_models.py --profile colab songs/*                        # on Colab (notebooks/colab.ipynb)
    uv run python spike/run_models.py --list

Output: spike/out/<song>/<run>/<stem>.wav (32-bit float, so nothing clips), <run>/result.json,
and spike/out/summary.{json,md} with one row per song x run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.io import decode, write_wav  # noqa: E402
from app.config import load_config  # noqa: E402
from app.pipeline import PipelineOptions, run_pipeline  # noqa: E402
from app.profiling import PeakMemory, Timer  # noqa: E402
from app.separators import OTHER, Registry, SamUnavailable  # noqa: E402

Stems = dict[str, np.ndarray]
RunFn = Callable[[np.ndarray, Registry], tuple[Stems, dict[str, Any]]]

GUITAR_MODEL, DEMUCS, VOCALS, HQ, SAM = "roformer_guitar_becruily", "demucs_6s", "vocals_kj", "hq_guitar", "sam_base"


@dataclass
class Run:
    name: str
    group: str                      # "local" or "sam"
    preload: list[tuple[str, dict]]  # (model, sam overrides) loaded before timing separation
    fn: RunFn
    help: str
    tags: list[str] = field(default_factory=list)


def _energy(x: np.ndarray) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def single(model: str, target: str) -> RunFn:
    def fn(mix: np.ndarray, reg: Registry) -> tuple[Stems, dict]:
        return reg.get(model).separate(mix, {target}), {}
    return fn


def sam_single(target: str, **overrides: Any) -> RunFn:
    def fn(mix: np.ndarray, reg: Registry) -> tuple[Stems, dict]:
        return reg.get(SAM, **overrides).separate(mix, {target}), {}
    return fn


def preclean_then_guitar(mix: np.ndarray, reg: Registry) -> tuple[Stems, dict]:
    vocals = reg.get(VOCALS).separate(mix, {"vocals"})
    guitar = reg.get(GUITAR_MODEL).separate(vocals[OTHER], {"guitar"})
    return {"vocals": vocals["vocals"], "guitar": guitar["guitar"], OTHER: mix - guitar["guitar"]}, {}


def ukulele_absorption(mix: np.ndarray, reg: Registry) -> tuple[Stems, dict]:
    """Does the guitar model put ukulele into its guitar stem? Look for ukulele on both sides of its split."""
    g = reg.get(GUITAR_MODEL).separate(mix, {"guitar"})
    sam = reg.get(SAM)
    in_guitar = sam.separate(g["guitar"], {"ukulele"})["ukulele"]
    in_other = sam.separate(g[OTHER], {"ukulele"})["ukulele"]
    e_g, e_o = _energy(in_guitar), _energy(in_other)
    share = e_g / (e_g + e_o) if e_g + e_o > 0 else float("nan")
    notes = {"ukulele_energy_share_in_guitar_stem": round(share, 3),
             "hint": "near 1.0 -> keep ukulele_source='guitar_family'; near 0 -> use 'other'"}
    return {"guitar": g["guitar"], OTHER: g[OTHER], "ukulele_from_guitar": in_guitar,
            "ukulele_from_other": in_other}, notes


def full_pipeline(mix: np.ndarray, reg: Registry) -> tuple[Stems, dict]:
    opts = PipelineOptions.from_config(reg.cfg, guitar_only=False, guitar=True, ukulele=True, split=True)
    result = run_pipeline(mix, opts, reg)
    return result.stems, {"stage_seconds": {k: round(v, 2) for k, v in result.timings_s.items()}}


def build_runs(cfg_sam: dict[str, Any], chunks: list[float], rerank: int) -> list[Run]:
    default_chunk = float(cfg_sam.get("chunk_s", 20.0))
    runs = [
        Run("guitar_roformer", "local", [(GUITAR_MODEL, {})], single(GUITAR_MODEL, "guitar"),
            "becruily Mel-Band RoFormer guitar on the full mix"),
        Run("guitar_demucs6s", "local", [(DEMUCS, {})], single(DEMUCS, "guitar"),
            "htdemucs_6s guitar stem on the full mix"),
        Run("guitar_preclean_roformer", "local", [(VOCALS, {}), (GUITAR_MODEL, {})], preclean_then_guitar,
            "vocal RoFormer first, then the guitar RoFormer on the instrumental"),
        Run("guitar_hq", "local", [], single(HQ, "guitar"),
            "HQ ensemble (weighted RoFormer + Demucs; members load lazily, so their load time is in separate_s)"),
    ]
    for target in ("ukulele", "electric_guitar", "acoustic_guitar"):
        for mode in ("mask", "raw"):
            runs.append(Run(f"sam_{target}_{mode}", "sam", [(SAM, {"output_mode": mode})],
                            sam_single(target, output_mode=mode),
                            f"SAM '{target}' on the full mix, output_mode={mode}"))
    for c in chunks:
        if c != default_chunk:
            runs.append(Run(f"sam_ukulele_mask_c{c:g}", "sam", [(SAM, {"chunk_s": c})],
                            sam_single("ukulele", chunk_s=c), f"SAM ukulele with {c:g} s windows (seam check)"))
    runs += [
        Run(f"sam_ukulele_rerank{rerank}", "sam", [(SAM, {"reranking_candidates": rerank})],
            sam_single("ukulele", reranking_candidates=rerank),
            f"SAM ukulele with {rerank} reranked candidates (torch/remote backends only)"),
        Run("sam_ukulele_spans", "sam", [(SAM, {"predict_spans": True})],
            sam_single("ukulele", predict_spans=True), "SAM ukulele with span prediction (torch/remote only)"),
        Run("ukulele_absorption", "sam", [(GUITAR_MODEL, {}), (SAM, {})], ukulele_absorption,
            "guitar RoFormer, then SAM 'ukulele' on its guitar stem and on its remainder"),
        Run("pipeline_full", "sam", [], full_pipeline,
            "the app's tree: guitar -> ukulele (SAM) -> electric/acoustic (SAM) -> rest"),
    ]
    return runs


def select_runs(runs: list[Run], spec: str) -> list[Run]:
    if spec == "all":
        return runs
    wanted = set(spec.split(","))
    chosen = [r for r in runs if r.name in wanted or r.group in wanted]
    unknown = wanted - {r.name for r in runs} - {r.group for r in runs}
    if unknown:
        raise SystemExit(f"unknown runs {sorted(unknown)}; use --list")
    return chosen


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "song"


def device_of(reg: Registry, model: str, overrides: dict) -> str:
    try:
        return reg.get(model, **overrides).device
    except Exception:  # noqa: BLE001 - informational only
        return "?"


def execute(run: Run, mix: np.ndarray, sr: int, reg: Registry, out_dir: Path, unload: bool) -> dict[str, Any]:
    duration = mix.shape[1] / sr
    record: dict[str, Any] = {"run": run.name, "duration_s": round(duration, 2), "help": run.help}
    if unload:
        reg.unload_all()
    try:
        with PeakMemory() as mem:
            with Timer() as t_load:
                for model, overrides in run.preload:
                    reg.get(model, **overrides).load()
            with Timer() as t_sep:
                stems, notes = run.fn(mix, reg)
        out_dir.mkdir(parents=True, exist_ok=True)
        for stem, audio in stems.items():
            write_wav(out_dir / f"{stem}.wav", audio, sr, subtype="FLOAT")
        record.update(
            status="ok", load_s=round(t_load.seconds, 2), separate_s=round(t_sep.seconds, 2),
            rtf=round(t_sep.seconds / duration, 3), memory=mem.report.to_dict(), notes=notes,
            stems=sorted(stems), peak_abs={k: round(float(np.abs(v).max()), 3) for k, v in stems.items()},
            devices={m: device_of(reg, m, o) for m, o in run.preload},
        )
    except SamUnavailable as err:
        record.update(status="skipped", error=str(err))
    except Exception as err:  # noqa: BLE001 - keep going, report at the end
        record.update(status="error", error=f"{type(err).__name__}: {err}",
                      traceback=traceback.format_exc(limit=6))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def write_summary(records: list[dict[str, Any]], out_root: Path) -> Path:
    (out_root / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
    lines = ["| song | run | status | device | load s | separate s | RTF | peak RSS MB | peak MPS/CUDA MB | notes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        mem = r.get("memory", {})
        accel = mem.get("mps_peak_mb") or mem.get("cuda_peak_mb") or ""
        notes = r.get("error") or ", ".join(f"{k}={v}" for k, v in r.get("notes", {}).items() if k != "hint")
        lines.append(f"| {r['song']} | {r['run']} | {r['status']} | {','.join(sorted(set(r.get('devices', {}).values())))} "
                     f"| {r.get('load_s', '')} | {r.get('separate_s', '')} | {r.get('rtf', '')} "
                     f"| {mem.get('rss_peak_mb', '')} | {accel} | {notes[:120]} |")
    path = out_root / "summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="*", type=Path)
    ap.add_argument("--config")
    ap.add_argument("--profile", help="config profile, e.g. colab (default: $GI_PROFILE)")
    ap.add_argument("--out", type=Path, default=ROOT / "spike" / "out")
    ap.add_argument("--runs", default="all", help="all | local | sam | comma-separated run names")
    ap.add_argument("--fake", action="store_true", help="weight-free stand-in models (plumbing check)")
    ap.add_argument("--sam-backend", choices=["remote", "torch", "mlx", "none"],
                    help="override config (default: config.toml / $SAM_BACKEND)")
    ap.add_argument("--device", choices=["auto", "cpu"], help="override device for msst models")
    ap.add_argument("--max-seconds", type=float, help="only process the first N seconds of each song")
    ap.add_argument("--sam-chunks", default="10,20,30", help="SAM window lengths to compare (seconds)")
    ap.add_argument("--rerank", type=int, default=4, help="candidates for the reranking run")
    ap.add_argument("--keep-loaded", action="store_true",
                    help="don't unload models between runs (faster; memory numbers then include earlier runs)")
    ap.add_argument("--list", action="store_true", help="list runs and exit")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, profile=args.profile)
    runs = build_runs(cfg.model(SAM), [float(c) for c in args.sam_chunks.split(",") if c], args.rerank)
    if args.list:
        for r in runs:
            print(f"{r.name:28s} [{r.group}] {r.help}")
        return 0
    if not args.songs:
        ap.error("give at least one song (e.g. spike/songs/*.mp3)")
    runs = select_runs(runs, args.runs)
    reg = Registry(cfg, fake=args.fake, sam_backend=args.sam_backend, device=args.device)
    sr = cfg.sample_rate

    records: list[dict[str, Any]] = []
    for song in args.songs:
        mix = decode(song, sr, max_seconds=args.max_seconds)
        name = slug(song.stem)
        print(f"\n== {song.name}: {mix.shape[1] / sr:.1f} s")
        for run in runs:
            print(f"  -> {run.name} ...", end="", flush=True)
            rec = execute(run, mix, sr, reg, args.out / name / run.name, unload=not args.keep_loaded)
            rec["song"] = name
            records.append(rec)
            if rec["status"] == "ok":
                print(f" ok  sep {rec['separate_s']} s  RTF {rec['rtf']}  RSS {rec['memory']['rss_peak_mb']} MB")
            else:
                print(f" {rec['status']}: {rec.get('error', '')[:160]}")
    reg.unload_all()
    summary = write_summary(records, args.out)
    print(f"\nSummary: {summary}")
    return 1 if any(r["status"] == "error" for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
