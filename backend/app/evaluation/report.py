"""Turn one or more eval output folders into report.md + results.csv.

Several folders can be merged (e.g. SAM systems run on Colab, local systems run on the Mac). When the same
(set, song, system, tag) appears more than once, the folder given last wins.
"""

from __future__ import annotations

import csv
import io
import statistics
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import hq
from .runner import OK, _read_jsonl
from .sets import ACOUSTIC, ELECTRIC, GUITAR, REST, UKULELE
from .systems import SYSTEMS

TARGETS = (GUITAR, ELECTRIC, ACOUSTIC, UKULELE, REST)
TARGET_TITLES = {GUITAR: "Guitar (all guitars)", ELECTRIC: "Electric guitar (split)",
                 ACOUSTIC: "Acoustic guitar (split)", UKULELE: "Ukulele", REST: "Rest (backing track)"}


@dataclass
class Results:
    runs: list[dict[str, Any]] = field(default_factory=list)          # results.jsonl rows (latest per key)
    grids: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=dict)   # (set, song) -> rows
    sessions: list[dict[str, Any]] = field(default_factory=list)
    folders: list[str] = field(default_factory=list)
    overridden: int = 0


def load_results(folders: Iterable[str | Path]) -> Results:
    res = Results()
    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for folder in folders:
        folder = Path(folder)
        if not (folder / "results.jsonl").is_file():
            raise FileNotFoundError(f"{folder}: no results.jsonl (is this an eval output folder?)")
        res.folders.append(str(folder))
        sessions = _read_jsonl(folder / "sessions.jsonl")
        res.sessions += [s | {"folder": str(folder)} for s in sessions]
        set_name = sessions[-1]["set_name"] if sessions else folder.name
        for row in _read_jsonl(folder / "results.jsonl"):
            key = (row.get("set", set_name), row["song"], row["system"], row.get("tag", ""))
            if key in latest and latest[key].get("status") == OK and row.get("status") != OK:
                continue                      # a later failure doesn't hide an earlier success
            if key in latest:
                res.overridden += 1
            latest[key] = row
        for g in _read_jsonl(folder / "hq_grid.jsonl"):
            res.grids[(set_name, g["song"])] = g["rows"]
    res.runs = list(latest.values())
    return res


def label(row: dict[str, Any]) -> str:
    return row["system"] + (f" [{row['tag']}]" if row.get("tag") else "")


def _fmt(v: float | None, nd: int = 2, signed: bool = False) -> str:
    if v is None:
        return "–"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def _med(vals: list[float]) -> float | None:
    return statistics.median(vals) if vals else None


def _mean(vals: list[float]) -> float | None:
    return statistics.fmean(vals) if vals else None


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def _system_order(labels: Iterable[str]) -> list[str]:
    order = list(SYSTEMS)
    return sorted(set(labels), key=lambda lab: (order.index(lab.split(" [")[0]) if lab.split(" [")[0] in order
                                                else len(order), lab))


def target_summary(res: Results, target: str) -> list[dict[str, Any]]:
    """Per system: medians/means over songs where the reference is present; leakage where it is absent;
    and Δ SDR vs the mix baseline on the same songs."""
    ok = [r for r in res.runs if r.get("status") == OK and target in r.get("scores", {})]
    base = {(r.get("set"), r["song"]): r["scores"][target]["sdr"] for r in ok if r["system"] == "mix"}
    out = []
    for lab in _system_order(label(r) for r in ok):
        rows = [r for r in ok if label(r) == lab]
        present = [r for r in rows if r["scores"][target].get("sdr") is not None]
        absent = [r for r in rows if r["scores"][target].get("leak_db") is not None]
        sdrs = [r["scores"][target]["sdr"] for r in present]
        deltas = [r["scores"][target]["sdr"] - base[(r.get("set"), r["song"])] for r in present
                  if base.get((r.get("set"), r["song"])) is not None]
        out.append({
            "system": lab, "n": len(present), "sdr_median": _med(sdrs), "sdr_mean": _mean(sdrs),
            "si_sdr_median": _med([r["scores"][target]["si_sdr"] for r in present
                                   if r["scores"][target].get("si_sdr") is not None]),
            "seg_sdr_median": _med([r["scores"][target]["seg_sdr"] for r in present
                                    if r["scores"][target].get("seg_sdr") is not None]),
            "delta_median": _med(deltas) if lab != "mix" else None,
            "n_absent": len(absent), "leak_median": _med([r["scores"][target]["leak_db"] for r in absent]),
        })
    return out


def runtime_summary(res: Results) -> list[list[str]]:
    rows = []
    ok = [r for r in res.runs if r.get("status") == OK and r["system"] != "mix"]
    for lab in _system_order(label(r) for r in ok):
        rs = [r for r in ok if label(r) == lab]
        rtf = _med([r["rtf"] for r in rs if r.get("rtf") is not None])
        secs = _med([r["seconds"] for r in rs if r.get("seconds") is not None])
        mem = [r.get("memory", {}) for r in rs]
        rss = max((m.get("rss_peak_mb") or 0 for m in mem), default=0)
        gpu = max((m.get("cuda_peak_mb") or m.get("mps_peak_mb") or 0 for m in mem), default=0)
        rows.append([lab, str(len(rs)), _fmt(rtf, 3), _fmt(secs, 1), f"{rss:.0f}", f"{gpu:.0f}" if gpu else "–"])
    return rows


def failures(res: Results) -> list[str]:
    seen: dict[tuple[str, str], int] = {}
    for r in res.runs:
        if r.get("status") == "error":
            k = (label(r), r.get("error", "")[:160])
            seen[k] = seen.get(k, 0) + 1
    return [f"- `{lab}` failed on {n} song(s): {err}" for (lab, err), n in seen.items()]


def hq_section(res: Results, margin_db: float, current_w: float | None) -> tuple[str, dict[str, Any] | None]:
    # songs keyed by set too, so two sets with the same song folder name don't collide
    rows = [r | {"song": f"{s}/{r['song']}"} for (s, _song), grid in res.grids.items() for r in grid]
    if not rows:
        return "No HQ grid yet: run the `roformer` and `demucs` systems together (`--systems local`).\n", None
    v = hq.verdict(rows, margin_db, current_w)
    if v is None:
        return "The HQ grid is incomplete.\n", None
    med = hq.medians(rows)
    show = sorted({0.0, 0.25, 0.5, 0.75, 1.0, v["best_w"], *([current_w] if current_w is not None else [])})
    table = _table(["RoFormer weight w", "median guitar SDR (dB)", "note"],
                   [[f"{w:g}", _fmt(med.get(w)), {0.0: "Demucs alone", 1.0: "RoFormer alone"}.get(w, "")
                     + (" ← best" if w == v["best_w"] else "") + (" ← config now" if w == current_w else "")]
                    for w in show])
    lines = [
        f"Scored on {v['songs']} song(s). HQ = w·RoFormer + (1−w)·Demucs.", "", table, "",
        f"- Best single model: **{v['better_single']}** "
        f"({_fmt(max(v['roformer_median'], v['demucs_median']))} dB median).",
        f"- Best blend: w = {v['best_w']:g} ({_fmt(v['best_median'])} dB). Leave-one-song-out "
        f"(w chosen without the song it is scored on): {_fmt(v['loo_median'])} dB.",
        f"- Gain over the better single model: {_fmt(v['gain_db'], signed=True)} dB "
        f"(needed: ≥ {margin_db:g} dB, since HQ doubles the run time).",
        f"- **Verdict: {'keep HQ' if v['keep'] else 'drop HQ'}.** Apply in `config.toml`:", "",
        "```toml", v["config"], "```",
    ]
    if v["songs"] < 5:
        lines.append(f"\n⚠️ Only {v['songs']} song(s): treat this as a hint, not a decision.")
    return "\n".join(lines) + "\n", v


def recommendations(res: Results, hq_v: dict[str, Any] | None) -> list[str]:
    def med_of(target: str, system: str) -> tuple[float | None, int]:
        for row in target_summary(res, target):
            if row["system"] == system:
                return row["sdr_median"], row["n"]
        return None, 0

    recs = []
    cands = {s: med_of(GUITAR, s) for s in ("roformer", "demucs", "preclean")}
    have = {s: v for s, v in cands.items() if v[0] is not None}
    if have:
        best = max(have, key=lambda s: have[s][0])  # type: ignore[arg-type,return-value]
        model = {"roformer": "roformer_guitar_becruily", "demucs": "demucs_6s", "preclean": "roformer_guitar_becruily"}
        recs.append(f"- **Guitar model:** `{best}` has the best median guitar SDR "
                    f"({_fmt(have[best][0])} dB over {have[best][1]} song(s)) → `[pipeline] guitar_model = "
                    f"\"{model[best]}\"`" + (" and suggest vocal pre-clean by default" if best == "preclean" else "")
                    + ".")
        if "preclean" in have and "roformer" in have:
            d = have["preclean"][0] - have["roformer"][0]  # type: ignore[operator]
            recs.append(f"- **Vocal pre-clean:** {_fmt(d, signed=True)} dB on guitar vs RoFormer alone.")
    if hq_v:
        recs.append(f"- **HQ:** {'keep, with w = ' + format(hq_v['best_w'], 'g') if hq_v['keep'] else 'drop'} "
                    "(see the HQ section).")
    split = {}
    for s in ("split", "split_acoustic"):
        e, n = med_of(ELECTRIC, s)
        a, _ = med_of(ACOUSTIC, s)
        if e is not None and a is not None:
            split[s] = ((e + a) / 2, n)
    if split:
        best = max(split, key=lambda s: split[s][0])
        prompt = "electric_guitar" if best == "split" else "acoustic_guitar"
        recs.append(f"- **Split prompt:** `{best}` has the best mean of electric and acoustic median SDR "
                    f"({_fmt(split[best][0])} dB, {split[best][1]} song(s)) → `[pipeline] split_prompt = \"{prompt}\"`.")
    oe, _ = med_of(ELECTRIC, "split_oracle")
    se, _ = med_of(ELECTRIC, "split")
    if oe is not None and se is not None:
        recs.append(f"- **Where split errors come from:** SAM on the true guitar stem scores {_fmt(oe)} dB on "
                    f"electric vs {_fmt(se)} dB after the guitar model, so {_fmt(oe - se)} dB is lost upstream.")
    uk = {s: med_of(UKULELE, s) for s in ("ukulele", "ukulele_other")}
    uk = {s: v for s, v in uk.items() if v[0] is not None}
    if uk:
        best = max(uk, key=lambda s: uk[s][0])  # type: ignore[arg-type,return-value]
        source = "guitar_family" if best == "ukulele" else "other"
        recs.append(f"- **Ukulele source:** `{best}` ({_fmt(uk[best][0])} dB median over {uk[best][1]} song(s)) → "
                    f"`[pipeline] ukulele_source = \"{source}\"`. Check ukulele leakage on songs without ukulele "
                    "below before trusting it.")
    return recs or ["- Not enough results yet for any recommendation."]


def per_song_table(res: Results, target: str = GUITAR) -> str:
    ok = [r for r in res.runs if r.get("status") == OK and r.get("scores", {}).get(target, {}).get("sdr") is not None]
    if not ok:
        return ""
    labs = _system_order(label(r) for r in ok)
    songs = sorted({(r.get("set", ""), r["song"]) for r in ok})
    lookup = {(r.get("set", ""), r["song"], label(r)): r["scores"][target]["sdr"] for r in ok}
    rows = [[f"{s}/{song}"] + [_fmt(lookup.get((s, song, lab))) for lab in labs] for s, song in songs]
    return _table(["song"] + labs, rows)


def build_report(res: Results, margin_db: float = hq.DEFAULT_MARGIN_DB, current_w: float | None = None) -> str:
    parts = ["# Evaluation report", ""]
    sets = sorted({r.get("set", "?") for r in res.runs})
    songs = {(r.get("set"), r["song"]) for r in res.runs}
    devices = sorted({(s["env"].get("cuda_device") or ("mps" if s["env"].get("mps") else "cpu"))
                      + (" (fake models)" if s["env"].get("fake") else "") for s in res.sessions if "env" in s})
    parts += [f"Sets: {', '.join(sets) or '–'} · {len(songs)} song(s) · folders: {', '.join(res.folders)}",
              f"Devices: {', '.join(devices) or '–'} · git: "
              f"{', '.join(sorted({str(s['env'].get('git_commit')) for s in res.sessions if 'env' in s})) or '–'}", ""]
    if any(s["env"].get("fake") for s in res.sessions if "env" in s):
        parts += ["> **Stand-in models (`--fake`)**: these numbers only check the plumbing; they say nothing "
                  "about quality.", ""]
    parts += ["SDR in dB, higher is better (MDX-style, whole song). SI-SDR ignores level. Seg = median of 1 s "
              "windows. Δ mix = median improvement over doing nothing (the mix as the estimate). Leakage = level "
              "of the estimate relative to the mix on songs that do NOT contain the target (lower is better).", ""]
    hq_text, hq_v = hq_section(res, margin_db, current_w)
    parts += ["## Recommendations", "", *recommendations(res, hq_v), ""]
    for target in TARGETS:
        summary = [s for s in target_summary(res, target) if s["n"] or s["n_absent"]]
        if not summary:
            continue
        parts += [f"## {TARGET_TITLES[target]}", "", _table(
            ["system", "songs", "SDR median", "SDR mean", "SI-SDR", "Seg", "Δ mix", "leak songs", "leakage dB"],
            [[s["system"], str(s["n"]), _fmt(s["sdr_median"]), _fmt(s["sdr_mean"]), _fmt(s["si_sdr_median"]),
              _fmt(s["seg_sdr_median"]), _fmt(s["delta_median"], signed=True), str(s["n_absent"]),
              _fmt(s["leak_median"], 1)] for s in summary]), ""]
    parts += ["## HQ mode (RoFormer + Demucs blend)", "", hq_text]
    rt = runtime_summary(res)
    if rt:
        parts += ["## Run time and memory", "", "RTF = processing time / audio length, including model loading "
                  "(the app's worker loads models per job too). Peak RSS = process memory; GPU = CUDA or MPS peak.",
                  "", _table(["system", "runs", "RTF median", "seconds median", "peak RSS MB", "peak GPU MB"], rt), ""]
    table = per_song_table(res)
    if table:
        parts += ["## Guitar SDR per song", "", table, ""]
    fails = failures(res)
    if fails:
        parts += ["## Failures", "", *fails, ""]
    if res.overridden:
        parts += [f"_{res.overridden} result(s) were superseded by a later run of the same song and system._", ""]
    return "\n".join(parts)


def results_csv(res: Results) -> str:
    buf = io.StringIO()
    fields = ["set", "song", "system", "tag", "status", "target", "ref", "sdr", "si_sdr", "seg_sdr", "leak_db",
              "ref_db", "est_db", "seconds", "rtf", "audio_s", "rss_peak_mb", "gpu_peak_mb", "error"]
    w = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for r in sorted(res.runs, key=lambda r: (r.get("set", ""), r["song"], r["system"], r.get("tag", ""))):
        mem = r.get("memory", {}) or {}
        base = {k: r.get(k) for k in ("set", "song", "system", "tag", "status", "seconds", "rtf", "audio_s", "error")}
        base |= {"rss_peak_mb": mem.get("rss_peak_mb"), "gpu_peak_mb": mem.get("cuda_peak_mb") or mem.get("mps_peak_mb")}
        scores = r.get("scores") or {}
        if not scores:
            w.writerow(base)
        for t, s in scores.items():
            w.writerow(base | {"target": t} | {k: s.get(k) for k in ("ref", "sdr", "si_sdr", "seg_sdr", "leak_db",
                                                                      "ref_db", "est_db")})
    return buf.getvalue()


def write_report(folders: list[str | Path], dest: str | Path | None = None, *,
                 margin_db: float = hq.DEFAULT_MARGIN_DB, current_w: float | None = None) -> Path:
    res = load_results(folders)
    dest = Path(dest) if dest else Path(folders[-1])
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "report.md").write_text(build_report(res, margin_db, current_w))
    (dest / "results.csv").write_text(results_csv(res))
    return dest / "report.md"
