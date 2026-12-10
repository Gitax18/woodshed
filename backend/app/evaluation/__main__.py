"""M3 evaluation CLI.

    # 1. make an eval set (once, on the machine that has the raw data)
    python -m app.evaluation prepare moisesdb ~/moisesdb --out eval/sets/moisesdb10 --limit 10 --excerpt 60
    python -m app.evaluation prepare moisesdb ~/moisesdb --list          # see the candidate songs
    python -m app.evaluation prepare mine eval/testset --out eval/sets/mine

    # 2. run systems on it (resumable: run the same command again after a disconnect)
    python -m app.evaluation run eval/sets/moisesdb10 --systems local                 # Mac: RoFormer, Demucs, HQ grid
    python -m app.evaluation run eval/sets/mine --systems sam --profile colab         # Colab: SAM systems
    python -m app.evaluation run eval/sets/mine --systems split --sam-override output_mode=raw

    # 3. one report from one or more output folders
    python -m app.evaluation report eval/out/moisesdb10 eval/out/mine --dest eval/out/combined

    python -m app.evaluation synth /tmp/raw          # synthetic raw sources (for make eval-fake and tests)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tomllib
from pathlib import Path
from typing import Any

from ..config import REPO_ROOT, load_config
from ..separators import Registry
from . import hq, report, sets, synthetic
from .runner import EvalOptions, run_eval
from .systems import GROUPS, SYSTEMS, resolve

DEFAULT_OUT = REPO_ROOT / "eval" / "out"


def parse_overrides(items: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--sam-override expects key=value, got {item!r}")
        try:
            value = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            value = raw
        out[key.strip()] = value
    return out


def cmd_prepare(args: argparse.Namespace) -> int:
    if args.list:
        if args.source != "moisesdb":
            raise sets.EvalSetError("--list only applies to moisesdb")
        rows = sets.moisesdb_candidates(sets.find_moisesdb(args.path))
        for r in sorted(rows, key=lambda r: (not r["split"], r["id"])):
            flags = [f for f, on in (("split", r["split"]), ("other plucked", r["other_plucked"]),
                                     ("bleed", r["bleed"])) if on]
            kinds = ",".join(r["guitar_types"])
            print(f"{r['id']}  {r['genre'][:14]:14}  {kinds:28}  {', '.join(flags):24}  {r['title']}")
        n_split = sum(r["split"] for r in rows)
        print(f"\n{len(rows)} song(s) with guitar; {n_split} score the acoustic/electric split.")
        return 0
    if not args.out:
        raise sets.EvalSetError("--out is required (e.g. eval/sets/moisesdb10)")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.force:
        raise sets.EvalSetError(f"{out} is not empty; use --force to add to it")
    if args.source == "moisesdb":
        ids = None
        if args.songs:
            ids = [line.strip() for line in Path(args.songs).read_text().splitlines()
                   if line.strip() and not line.startswith("#")]
        metas = sets.prepare_moisesdb(args.path, out, limit=args.limit, ids=ids, excerpt_s=args.excerpt)
    else:
        metas = sets.prepare_mine(args.path, out, excerpt_s=args.excerpt)
    for m in metas:
        refs = ", ".join(f"{k}:{v}" for k, v in m["refs"].items())
        print(f"{m['name']:48} {m['duration_s']:6.1f} s  {refs}")
    print(f"\nWrote {len(metas)} song(s) to {out}.")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, profile=args.profile)
    overrides = parse_overrides(args.sam_override or [])
    tag = ",".join(f"{k}={v}" for k, v in sorted(overrides.items()))
    set_dir = Path(args.set)
    out = Path(args.out) if args.out else DEFAULT_OUT / (set_dir.name + (f"-{_safe(tag)}" if tag else ""))
    registry = Registry(cfg, fake=args.fake, sam_backend=args.sam_backend, device=args.device,
                        sam_overrides=overrides)
    opts = EvalOptions(set_dir=set_dir, out=out, systems=resolve(args.systems), tag=tag,
                       songs=[s for s in (args.songs or "").split(",") if s] or None, save_stems=args.save_stems,
                       grid=not args.no_grid, argv=sys.argv[1:])
    print(f"Evaluating {', '.join(s.name for s in opts.systems)} on {set_dir} -> {out}"
          + (" (stand-in models)" if args.fake else ""), flush=True)
    counts = run_eval(opts, cfg, registry, on_event=lambda m: print(m, flush=True))
    print(f"\nDone: {counts['ok']} run, {counts['skipped']} skipped (missing references), "
          f"{counts['error']} failed, {counts['resumed']} already done earlier.")
    if not args.no_report:
        path = report.write_report([out], margin_db=args.hq_margin, current_w=_current_w(cfg))
        print(f"Report: {path}")
    return 1 if counts["error"] and not counts["ok"] else 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, profile=args.profile)
    path = report.write_report(args.folders, args.dest, margin_db=args.hq_margin, current_w=_current_w(cfg))
    print(path.read_text() if args.print else f"Report: {path}")
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    root = Path(args.dest)
    synthetic.write_fake_moisesdb(root / "moisesdb", seconds=args.seconds)
    synthetic.write_fake_mine(root / "mine", seconds=args.seconds)
    print(json.dumps({"moisesdb": str(root / "moisesdb"), "mine": str(root / "mine")}))
    return 0


def _current_w(cfg: Any) -> float | None:
    spec = cfg.models.get("hq_guitar")
    return hq.config_weight(list(spec["weights"])) if spec and spec.get("weights") else None


def _safe(tag: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in tag)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m app.evaluation", description="M3: evaluate the separation pipeline",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="make an eval set from MoisesDB or your own recordings")
    p.add_argument("source", choices=["moisesdb", "mine"])
    p.add_argument("path", help="MoisesDB folder (holds <uuid>/data.json) or your testset folder")
    p.add_argument("--out", help="eval set folder to write (e.g. eval/sets/moisesdb10)")
    p.add_argument("--limit", type=int, default=10, help="MoisesDB: number of songs (default 10)")
    p.add_argument("--songs", help="MoisesDB: file with one song id per line (overrides --limit)")
    p.add_argument("--excerpt", type=float, help="keep only this many seconds per song (the busiest part)")
    p.add_argument("--list", action="store_true", help="MoisesDB: list the songs with guitar and stop")
    p.add_argument("--force", action="store_true", help="write into a non-empty --out folder")
    p.set_defaults(fn=cmd_prepare)

    r = sub.add_parser("run", help="run systems on an eval set (resumable)")
    r.add_argument("set", help="eval set folder (from `prepare`)")
    r.add_argument("--out", help="output folder (default: eval/out/<set name>)")
    r.add_argument("--systems", default="all",
                   help=f"groups {', '.join(GROUPS)} or names {', '.join(SYSTEMS)} (comma-separated; default all)")
    r.add_argument("--songs", help="comma-separated song folder names (default: every song)")
    r.add_argument("--config")
    r.add_argument("--profile", help="config profile, e.g. colab (default: $GI_PROFILE)")
    r.add_argument("--fake", action="store_true", help="weight-free stand-in models (plumbing check)")
    r.add_argument("--sam-backend", choices=["remote", "torch", "mlx", "none"], help="override config")
    r.add_argument("--device", choices=["auto", "cpu"], help="device for RoFormer/Demucs")
    r.add_argument("--sam-override", action="append", metavar="KEY=VALUE",
                   help="SAM setting for this run, e.g. output_mode=\"raw\" or chunk_s=30 (rows are tagged)")
    r.add_argument("--save-stems", action="store_true", help="also write every estimate as WAV (for listening)")
    r.add_argument("--no-grid", action="store_true", help="skip the HQ weight grid")
    r.add_argument("--no-report", action="store_true")
    r.add_argument("--hq-margin", type=float, default=hq.DEFAULT_MARGIN_DB,
                   help="dB HQ must gain over the better single model to be kept (default %(default)s)")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="report.md + results.csv from one or more output folders")
    rp.add_argument("folders", nargs="+")
    rp.add_argument("--dest", help="where to write (default: the last folder)")
    rp.add_argument("--config")
    rp.add_argument("--profile")
    rp.add_argument("--hq-margin", type=float, default=hq.DEFAULT_MARGIN_DB)
    rp.add_argument("--print", action="store_true", help="also print the report")
    rp.set_defaults(fn=cmd_report)

    sy = sub.add_parser("synth", help="write synthetic raw sources (MoisesDB-shaped + your-recordings-shaped)")
    sy.add_argument("dest")
    sy.add_argument("--seconds", type=float, default=8.0)
    sy.set_defaults(fn=cmd_synth)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    try:
        return int(args.fn(args) or 0)
    except (sets.EvalSetError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Finished results are saved: run the same command again to continue.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
