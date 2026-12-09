"""Command line: separate songs into stems, and check what this machine can run.

    python -m app.cli separate song.mp3                         # guitar + rest of mix
    python -m app.cli separate song.mp3 --ukulele --split --mp3 --zip
    python -m app.cli separate --profile colab songs/*          # on Google Colab (notebooks/colab.ipynb)
    python -m app.cli separate --fake song.mp3                  # weight-free stand-ins (plumbing check)
    python -m app.cli doctor [--sam] [--json]                   # GPU, memory, packages, weights, token
    gi separate ... / gi doctor                                 # the same, once the package is installed

Output per song, in <out>/<song>/: one 24-bit WAV per stem (optionally an MP3 too) and job.json, the
result manifest (RESULT_FORMAT, version RESULT_VERSION). The web app will import these folders/zips
(planned for M1), so stems separated on Colab can be played in the practice player on the Mac.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import sys
import traceback
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from .audio.io import decode, encode_mp3, write_wav
from .audio.probe import AudioValidationError, validate
from .config import REPO_ROOT, AppConfig, load_config
from .pipeline import PipelineOptions, run_pipeline
from .pipeline.run import GUITAR, REST, UKULELE
from .profiling import PeakMemory, Timer
from .separators import Registry, SamUnavailable

RESULT_FORMAT = "guitar-isolator-result"
RESULT_VERSION = 1
GB = 1024 ** 3


# ---------------------------------------------------------------------------------------------
# environment (shared by `doctor` and job.json)
# ---------------------------------------------------------------------------------------------

def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def in_colab() -> bool:
    return "COLAB_RELEASE_TAG" in os.environ or has_module("google.colab")


def environment() -> dict[str, Any]:
    """Facts about this machine. Imports torch if installed (a few seconds), never loads a model."""
    import psutil

    vm = psutil.virtual_memory()
    env: dict[str, Any] = {
        "python": platform.python_version(), "platform": platform.platform(terse=True),
        "colab": in_colab(), "ram_total_gb": round(vm.total / GB, 1), "ram_available_gb": round(vm.available / GB, 1),
        "disk_free_gb": round(shutil.disk_usage(REPO_ROOT).free / GB, 1),
        "ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe")),
        "packages": {m: has_module(m) for m in ("torch", "msst", "sam_audio", "mlx_audio")},
        "torch": None, "cuda": None, "mps": False,
    }
    if env["packages"]["torch"]:
        import torch

        env["torch"] = torch.__version__
        env["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            cap = torch.cuda.get_device_capability(0)
            env["cuda"] = {"device": props.name, "vram_gb": round(props.total_memory / GB, 1),
                           "capability": f"{cap[0]}.{cap[1]}", "native_bf16": cap >= (8, 0),
                           "cuda_version": torch.version.cuda}
    return env


def hf_token_present() -> bool:
    if os.environ.get("HF_TOKEN"):
        return True
    try:
        from huggingface_hub import get_token
    except ImportError:
        return False
    try:
        return bool(get_token())
    except Exception:  # noqa: BLE001 - e.g. Colab secret access not granted
        return False


def missing_weights(cfg: AppConfig) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name, spec in cfg.models.items():
        if spec.get("kind") != "msst":
            continue
        missing = [spec[k] for k in ("config", "checkpoint") if not cfg.path(spec[k]).is_file()]
        if missing:
            out[name] = missing
    return out


def doctor_warnings(env: dict[str, Any], cfg: AppConfig, token: bool, missing: dict[str, list[str]]) -> list[str]:
    sam = cfg.model(cfg.pipeline.get("sam_model", "sam_base"))
    warn = []
    if tuple(int(x) for x in env["python"].split(".")[:2]) < (3, 11):
        warn.append("Python 3.11+ is required (SAM Audio needs it).")
    if not (env["ffmpeg"] and env["ffprobe"]):
        warn.append("ffmpeg/ffprobe not found on PATH: decoding and validation need them.")
    if not env["packages"]["msst"]:
        warn.append("msst is not installed: install the `models` extra (pip install -e '.[models]').")
    if missing:
        warn.append(f"model weights missing for {sorted(missing)}: run scripts/fetch_models.py.")
    backend = str(sam.get("backend", "none")).lower()
    if backend == "torch":
        if not env["packages"]["sam_audio"]:
            warn.append("SAM backend is torch but sam_audio is not installed: pip install -r requirements/sam-cuda.txt")
        if not env["cuda"]:
            warn.append("SAM backend is torch but there is no CUDA GPU (on Colab: Runtime > Change runtime type > T4 GPU).")
        elif env["cuda"]["vram_gb"] < 14.5:
            warn.append(f"GPU has {env['cuda']['vram_gb']} GB: SAM base may not fit; try SAM_MODEL_ID=facebook/sam-audio-small.")
        if not token:
            warn.append("No Hugging Face token: SAM Audio is gated (set HF_TOKEN, or a Colab secret named HF_TOKEN).")
    if backend == "mlx" and not env["packages"]["mlx_audio"]:
        warn.append("SAM backend is mlx but mlx-audio is not installed (macOS: uv sync --extra mlx).")
    if env["cuda"] is None and not env["mps"] and env["packages"]["torch"]:
        warn.append("No GPU: RoFormer/Demucs will run on the CPU (several times slower than real time).")
    return warn


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, profile=args.profile)
    env = environment()
    token = hf_token_present()
    missing = missing_weights(cfg)
    sam_name = cfg.pipeline.get("sam_model", "sam_base")
    sam = cfg.model(sam_name)
    report: dict[str, Any] = {
        "environment": env, "hf_token": token, "missing_weights": missing,
        "config": {"profile": cfg.profile, "guitar_model": cfg.pipeline.get("guitar_model"),
                   "sam": {k: sam.get(k) for k in ("backend", "model_id", "device", "dtype", "chunk_s",
                                                   "overlap_s", "drop_modules", "predict_spans")}},
    }
    report["warnings"] = doctor_warnings(env, cfg, token, missing)
    if args.sam:
        report["sam_load"] = try_load_sam(cfg, sam_name)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_doctor(report)
    return 1 if args.strict and report["warnings"] else 0


def try_load_sam(cfg: AppConfig, name: str) -> dict[str, Any]:
    """Load SAM once and report its submodules' sizes (for drop_modules) and memory used."""
    reg = Registry(cfg)
    try:
        sep = reg.get(name)
        with PeakMemory() as mem, Timer() as t:
            sep.load()
        info = {"status": "ok", "load_s": round(t.seconds, 1), "memory": mem.report.to_dict(),
                "backend": sep.backend.info()}
    except Exception as err:  # noqa: BLE001 - diagnostic
        info = {"status": "error", "error": f"{type(err).__name__}: {err}"}
    finally:
        reg.unload_all()
    return info


def print_doctor(r: dict[str, Any]) -> None:
    env = r["environment"]
    cuda = env["cuda"]
    gpu = (f"{cuda['device']}, {cuda['vram_gb']} GB, compute {cuda['capability']}, "
           f"native bf16: {'yes' if cuda['native_bf16'] else 'no'}") if cuda else ("Apple MPS" if env["mps"] else "none")
    pk = env["packages"]
    lines = [
        f"Python      {env['python']} on {env['platform']}{'  (Google Colab)' if env['colab'] else ''}",
        f"GPU         {gpu}",
        f"RAM         {env['ram_available_gb']} of {env['ram_total_gb']} GB free; disk {env['disk_free_gb']} GB free",
        f"torch       {env['torch'] or 'not installed'}",
        "packages    " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in pk.items()),
        f"ffmpeg      {'yes' if env['ffmpeg'] and env['ffprobe'] else 'MISSING'}",
        f"HF token    {'yes' if r['hf_token'] else 'no'}",
        f"profile     {r['config']['profile'] or '(none)'}",
        "SAM         " + ", ".join(f"{k}={v}" for k, v in r["config"]["sam"].items() if v not in (None, [], "")),
        f"weights     {'all present' if not r['missing_weights'] else 'missing: ' + ', '.join(r['missing_weights'])}",
    ]
    if "sam_load" in r:
        s = r["sam_load"]
        if s["status"] == "ok":
            b = s["backend"]
            lines.append(f"SAM load    ok in {s['load_s']} s, dtype {b.get('dtype')}, "
                         f"peak CUDA {s['memory'].get('cuda_peak_mb')} MB, peak RSS {s['memory'].get('rss_peak_mb')} MB")
            for mod, mb in sorted(b.get("modules_mb", {}).items(), key=lambda kv: -kv[1]):
                lines.append(f"              {mod:28s} {mb:9.1f} MB{'  (dropped)' if mod in b.get('dropped_modules', []) else ''}")
        else:
            lines.append(f"SAM load    FAILED: {s['error']}")
    print("\n".join(lines))
    if r["warnings"]:
        print("\nWarnings:")
        for w in r["warnings"]:
            print(f"  - {w}")
    else:
        print("\nNo problems found.")


# ---------------------------------------------------------------------------------------------
# separate
# ---------------------------------------------------------------------------------------------

def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "song"


def unique_dir(parent: Path, name: str, overwrite: bool) -> Path:
    path = parent / name
    if overwrite or not path.exists():
        return path
    i = 2
    while (parent / f"{name}-{i}").exists():
        i += 1
    return parent / f"{name}-{i}"


class ProgressPrinter:
    """One line per stage change and every 10 %: readable in a terminal and in a notebook cell."""

    def __init__(self) -> None:
        self.stage = ""
        self.step = -1

    def __call__(self, frac: float, stage: str) -> None:
        step = int(frac * 10)
        if stage != self.stage or step != self.step:
            self.stage, self.step = stage, step
            print(f"    {frac * 100:5.1f} %  {stage}", flush=True)


def separate_one(song: Path, cfg: AppConfig, reg: Registry, opts: PipelineOptions,
                 args: argparse.Namespace) -> dict[str, Any]:
    limits = cfg.raw.get("audio", {})
    probed = validate(song, max_duration_s=math.inf if args.max_seconds else float(limits.get("max_duration_s", 600)),
                      max_bytes=int(float(limits.get("max_upload_mb", 100)) * 1024 * 1024))
    sr = cfg.sample_rate
    mix = decode(song, sr, max_seconds=args.max_seconds)
    duration = mix.shape[1] / sr
    print(f"\n== {song.name}: {duration:.1f} s, stems {', '.join(opts.output_stems)}", flush=True)
    with PeakMemory() as mem, Timer() as timer:
        result = run_pipeline(mix, opts, reg, progress=ProgressPrinter())
    stems = result.stems
    partition_error = float(np.abs(sum(stems[k] for k in (GUITAR, UKULELE, REST) if k in stems) - mix).max())

    out_dir = unique_dir(args.out, slug(song.stem), args.overwrite)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name, audio in stems.items():
        wav = write_wav(out_dir / f"{name}.wav", audio, sr, subtype="PCM_24")
        peak = float(np.abs(audio).max())
        entry = {"name": name, "wav": wav.name, "peak_abs": round(peak, 4), "clipped": peak > 1.0}
        if args.mp3:
            entry["mp3"] = encode_mp3(wav, out_dir / f"{name}.mp3").name
        files.append(entry)

    manifest = {
        "format": RESULT_FORMAT, "version": RESULT_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "source": {"file": song.name, "format": probed.format_name, "codec": probed.codec_name,
                   "duration_s": round(probed.duration_s, 2)},
        "processed_s": round(duration, 2), "sample_rate": sr, "profile": cfg.profile, "fake": bool(args.fake),
        "options": opts.to_dict(), "stems": files,
        "stages": [{"name": s.name, "model": s.model, "seconds": round(result.timings_s.get(s.name, 0.0), 2)}
                   for s in result.stages],
        "total_s": round(timer.seconds, 2), "rtf": round(timer.seconds / duration, 3) if duration else None,
        "memory": mem.report.to_dict(), "partition_error": partition_error,
        "environment": args.env,
    }
    (out_dir / "job.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.zip:
        zip_path = out_dir.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(out_dir.iterdir()):
                zf.write(f, f"{out_dir.name}/{f.name}")
        manifest["zip"] = str(zip_path)
    print(f"    done in {timer.seconds:.1f} s (RTF {manifest['rtf']}) -> {out_dir}", flush=True)
    return manifest


def cmd_separate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, profile=args.profile)
    opts = PipelineOptions.from_config(cfg, guitar=not args.no_guitar, ukulele=args.ukulele, split=args.split,
                                       hq=args.hq, preclean=args.preclean, ukulele_source=args.ukulele_source)
    if args.keep_loaded:
        opts.unload_between_stages = False
    try:
        opts.validate()
    except ValueError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    reg = Registry(cfg, fake=args.fake, sam_backend=args.sam_backend, device=args.device)
    args.env = environment()
    failures = 0
    for song in args.songs:
        try:
            separate_one(song, cfg, reg, opts, args)
        except (AudioValidationError, SamUnavailable, FileNotFoundError) as err:
            print(f"\n== {song.name}: FAILED: {err}", file=sys.stderr)
            failures += 1
        except Exception as err:  # noqa: BLE001 - keep going with the next song
            print(f"\n== {song.name}: FAILED: {type(err).__name__}: {err}", file=sys.stderr)
            traceback.print_exc(limit=8)
            failures += 1
    reg.unload_all()
    print(f"\n{len(args.songs) - failures} of {len(args.songs)} songs separated into {args.out}")
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="config file (default: $GI_CONFIG or config.toml)")
    common.add_argument("--profile", help="config overlay, e.g. colab (default: $GI_PROFILE)")
    sub = ap.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("separate", parents=[common], help="separate songs into stems")
    sp.add_argument("songs", nargs="+", type=Path)
    sp.add_argument("--out", type=Path, default=REPO_ROOT / "results", help="output folder (default: results/)")
    sp.add_argument("--no-guitar", action="store_true", help="ukulele only")
    sp.add_argument("--ukulele", action="store_true", help="also extract ukulele (SAM Audio)")
    sp.add_argument("--split", action="store_true", help="split guitar into electric/acoustic (SAM Audio)")
    sp.add_argument("--hq", action="store_true", help="HQ guitar: weighted average of RoFormer and Demucs")
    sp.add_argument("--preclean", action="store_true", help="remove vocals before the guitar model")
    sp.add_argument("--ukulele-source", choices=["guitar_family", "other"], help="override config")
    sp.add_argument("--sam-backend", choices=["remote", "torch", "mlx", "none"], help="override config")
    sp.add_argument("--device", choices=["auto", "cpu"], help="device for RoFormer/Demucs (default: auto)")
    sp.add_argument("--max-seconds", type=float, help="only the first N seconds (quick tests)")
    sp.add_argument("--mp3", action="store_true", help="also write 192 kbps MP3s")
    sp.add_argument("--zip", action="store_true", help="also write <out>/<song>.zip")
    sp.add_argument("--overwrite", action="store_true", help="reuse <out>/<song>/ instead of <song>-2/")
    sp.add_argument("--keep-loaded", action="store_true",
                    help="keep models loaded between stages (faster for several songs; needs more memory)")
    sp.add_argument("--fake", action="store_true", help="weight-free stand-in models (plumbing check)")
    sp.set_defaults(func=cmd_separate)

    dp = sub.add_parser("doctor", parents=[common], help="check GPU, memory, packages, weights and token")
    dp.add_argument("--sam", action="store_true", help="also load SAM Audio once and report its memory")
    dp.add_argument("--json", action="store_true")
    dp.add_argument("--strict", action="store_true", help="exit 1 if there are warnings")
    dp.set_defaults(func=cmd_doctor)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
