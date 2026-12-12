"""Command line: separate songs, check this machine, and run the web app.

    python -m app.cli separate song.mp3 [--mp3 --zip]   # guitar + rest of the mix, in results/<song>/
    python -m app.cli separate --fake song.mp3          # weight-free stand-in (plumbing check)
    python -m app.cli doctor [--json]                   # GPU, memory, packages, weights
    python -m app.cli serve [--fake] / worker [--fake]  # the web app's API / job worker (make dev)
    gi separate ... / gi doctor                         # the same, once the package is installed
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any

from .audio.probe import AudioValidationError
from .config import REPO_ROOT, AppConfig, load_config
from .jobs.runner import process
from .separators import Registry

GB = 1024 ** 3


# ---------------------------------------------------------------------------------------------
# environment (shared by `doctor` and job.json)
# ---------------------------------------------------------------------------------------------

def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def environment() -> dict[str, Any]:
    """Facts about this machine. Imports torch if installed (a few seconds), never loads a model."""
    import psutil

    vm = psutil.virtual_memory()
    env: dict[str, Any] = {
        "python": platform.python_version(), "platform": platform.platform(terse=True),
        "ram_total_gb": round(vm.total / GB, 1), "ram_available_gb": round(vm.available / GB, 1),
        "disk_free_gb": round(shutil.disk_usage(REPO_ROOT).free / GB, 1),
        "ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe")),
        "packages": {m: has_module(m) for m in ("torch", "msst")},
        "torch": None, "cuda": None, "mps": False,
    }
    if env["packages"]["torch"]:
        import torch

        env["torch"] = torch.__version__
        env["mps"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["cuda"] = {"device": props.name, "vram_gb": round(props.total_memory / GB, 1),
                           "cuda_version": torch.version.cuda}
    return env


def doctor_warnings(env: dict[str, Any], missing: list[str]) -> list[str]:
    warn = []
    if tuple(int(x) for x in env["python"].split(".")[:2]) < (3, 11):
        warn.append("Python 3.11+ is required.")
    if not (env["ffmpeg"] and env["ffprobe"]):
        warn.append("ffmpeg/ffprobe not found on PATH: decoding and validation need them.")
    if not env["packages"]["msst"]:
        warn.append("msst is not installed: run `make setup`.")
    if missing:
        warn.append(f"model weights missing for {missing}: run `make fetch-models`.")
    if env["cuda"] is None and not env["mps"] and env["packages"]["torch"]:
        warn.append("No GPU: the model will run on the CPU (several times slower than real time).")
    return warn


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    env = environment()
    missing = cfg.missing_weights()
    report: dict[str, Any] = {"environment": env, "missing_weights": missing, "guitar_model": cfg.guitar_model,
                              "warnings": doctor_warnings(env, missing)}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_doctor(report)
    return 1 if args.strict and report["warnings"] else 0


def print_doctor(r: dict[str, Any]) -> None:
    env = r["environment"]
    cuda = env["cuda"]
    gpu = f"{cuda['device']}, {cuda['vram_gb']} GB" if cuda else ("Apple MPS" if env["mps"] else "none")
    lines = [
        f"Python      {env['python']} on {env['platform']}",
        f"GPU         {gpu}",
        f"RAM         {env['ram_available_gb']} of {env['ram_total_gb']} GB free; disk {env['disk_free_gb']} GB free",
        f"torch       {env['torch'] or 'not installed'}",
        "packages    " + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in env["packages"].items()),
        f"ffmpeg      {'yes' if env['ffmpeg'] and env['ffprobe'] else 'MISSING'}",
        f"weights     {'all present' if not r['missing_weights'] else 'missing: ' + ', '.join(r['missing_weights'])}",
    ]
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


def separate_one(song: Path, cfg: AppConfig, reg: Registry, args: argparse.Namespace) -> None:
    out_dir = unique_dir(args.out, slug(song.stem), args.overwrite)
    print(f"\n== {song.name}", flush=True)
    manifest = process(song, out_dir, reg, cfg, progress=ProgressPrinter(), mp3=args.mp3,
                       zip_path=out_dir.with_suffix(".zip") if args.zip else None,
                       max_seconds=args.max_seconds, env=args.env, fake=bool(args.fake))
    print(f"    {manifest['processed_s']:.1f} s of audio done in {manifest['total_s']:.1f} s "
          f"(RTF {manifest['rtf']}) -> {out_dir}", flush=True)


def cmd_separate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    reg = Registry(cfg, fake=args.fake, device=args.device)
    args.env = environment()
    failures = 0
    for song in args.songs:
        try:
            separate_one(song, cfg, reg, args)
        except (AudioValidationError, FileNotFoundError) as err:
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
# web app
# ---------------------------------------------------------------------------------------------

def _export_config_env(args: argparse.Namespace) -> None:
    """The API/worker read config through load_config(); pass --config/--fake on as env vars."""
    if args.config:
        os.environ["GI_CONFIG"] = str(Path(args.config).resolve())
    if args.fake:
        os.environ["GI_FAKE"] = "1"


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .settings import Settings

    _export_config_env(args)
    settings = Settings.from_config(load_config())
    uvicorn.run("app.api:create_default_app", factory=True, host=args.host or settings.host,
                port=args.port or settings.port, reload=args.reload,
                reload_dirs=[str(Path(__file__).resolve().parent)] if args.reload else None)
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    from . import worker

    _export_config_env(args)
    return worker.main(["--once"] if args.once else [])


# ---------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="gi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="config file (default: $GI_CONFIG or config.toml)")
    sub = ap.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("separate", parents=[common], help="separate songs into guitar and the rest")
    sp.add_argument("songs", nargs="+", type=Path)
    sp.add_argument("--out", type=Path, default=REPO_ROOT / "results", help="output folder (default: results/)")
    sp.add_argument("--device", choices=["auto", "cpu"], help="device for the model (default: auto)")
    sp.add_argument("--max-seconds", type=float, help="only the first N seconds (quick tests)")
    sp.add_argument("--mp3", action="store_true", help="also write 192 kbps MP3s")
    sp.add_argument("--zip", action="store_true", help="also write <out>/<song>.zip")
    sp.add_argument("--overwrite", action="store_true", help="reuse <out>/<song>/ instead of <song>-2/")
    sp.add_argument("--fake", action="store_true", help="weight-free stand-in model (plumbing check)")
    sp.set_defaults(func=cmd_separate)

    sv = sub.add_parser("serve", parents=[common], help="run the web API (the worker runs separately)")
    sv.add_argument("--host", help="default: [server] host (127.0.0.1)")
    sv.add_argument("--port", type=int, help="default: [server] port (8000)")
    sv.add_argument("--reload", action="store_true", help="restart when code changes (development)")
    sv.add_argument("--fake", action="store_true", help="weight-free stand-in models (sets GI_FAKE=1)")
    sv.set_defaults(func=cmd_serve)

    wp = sub.add_parser("worker", parents=[common], help="run the job worker (separates queued uploads)")
    wp.add_argument("--fake", action="store_true", help="weight-free stand-in models (also GI_FAKE=1)")
    wp.add_argument("--once", action="store_true", help="process at most one queued job, then exit")
    wp.set_defaults(func=cmd_worker)

    dp = sub.add_parser("doctor", parents=[common], help="check GPU, memory, packages and weights")
    dp.add_argument("--json", action="store_true")
    dp.add_argument("--strict", action="store_true", help="exit 1 if there are warnings")
    dp.set_defaults(func=cmd_doctor)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
