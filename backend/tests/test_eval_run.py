from __future__ import annotations

import json

import pytest
from app.evaluation import report, sets, synthetic
from app.evaluation.__main__ import main, parse_overrides
from app.evaluation.runner import EvalOptions, done_keys, run_eval
from app.evaluation.systems import SYSTEMS, resolve
from app.separators import Registry


@pytest.fixture(scope="module")
def eval_sets(tmp_path_factory):
    root = tmp_path_factory.mktemp("evalsets")
    synthetic.write_fake_moisesdb(root / "raw_m", seconds=3.0)
    synthetic.write_fake_mine(root / "raw_mine", seconds=3.0)
    sets.prepare_moisesdb(root / "raw_m", root / "moisesdb", limit=10)
    sets.prepare_mine(root / "raw_mine", root / "mine")
    return root


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_resolve_systems():
    assert [s.name for s in resolve("local")] == ["mix", "roformer", "demucs", "preclean"]
    assert [s.name for s in resolve("roformer,local")][0] == "roformer"
    assert len(resolve("all")) == len(SYSTEMS)
    with pytest.raises(ValueError):
        resolve("nope")


def test_run_all_systems_then_report(eval_sets, cfg, tmp_path):
    out = tmp_path / "out"
    opts = EvalOptions(eval_sets / "mine", out, resolve("all"), save_stems=True)
    counts = run_eval(opts, cfg, Registry(cfg, fake=True), on_event=lambda m: None)
    assert counts["error"] == 0 and counts["ok"] > 0 and counts["skipped"] > 0
    rows = {(r["song"], r["system"]): r for r in _jsonl(out / "results.jsonl")}
    # split systems need electric/acoustic references: only band-split has them
    assert rows[("band-split", "split")]["status"] == "ok"
    assert rows[("strum-and-uke", "split")]["status"] == "skipped"
    split = rows[("band-split", "split")]["scores"]
    assert {"guitar", "electric_guitar", "acoustic_guitar", "rest"} <= set(split)
    # no guitar in uke-solo: the guitar estimate is scored as leakage
    g = rows[("uke-solo", "roformer")]["scores"]["guitar"]
    assert g["sdr"] is None and g["leak_db"] is not None and g["ref"] == "absent"
    # the baseline is not scored against absent references
    assert "electric_guitar" not in rows[("uke-solo", "mix")]["scores"]
    assert rows[("band-split", "roformer")]["rtf"] is not None and "rss_peak_mb" in rows[("band-split", "roformer")]["memory"]
    assert {g["song"] for g in _jsonl(out / "hq_grid.jsonl")} == {"band-split", "strum-and-uke"}
    assert (out / "stems" / "band-split" / "split" / "electric_guitar.wav").is_file()
    session = _jsonl(out / "sessions.jsonl")[0]
    assert session["env"]["fake"] is True and session["set_name"] == "mine"

    path = report.write_report([out], current_w=0.6)
    text = path.read_text()
    for heading in ("## Recommendations", "## Guitar (all guitars)", "## Electric guitar (split)", "## Ukulele",
                    "## HQ mode", "## Run time and memory", "Stand-in models"):
        assert heading in text
    assert "Verdict: drop HQ" in text           # both fake guitar models are the same band-pass
    csv_text = (out / "results.csv").read_text()
    assert csv_text.splitlines()[0].startswith("set,song,system") and "band-split,split" in csv_text


def test_resume_skips_done_work(eval_sets, cfg, tmp_path):
    out = tmp_path / "out"
    reg = Registry(cfg, fake=True)
    run_eval(EvalOptions(eval_sets / "mine", out, resolve("mix,roformer"), songs=["band-split"]), cfg, reg)
    assert not (out / "hq_grid.jsonl").exists()                 # demucs not run yet
    counts = run_eval(EvalOptions(eval_sets / "mine", out, resolve("local"), songs=["band-split"]), cfg, reg)
    assert counts["resumed"] == 2 and counts["ok"] == 2         # demucs + preclean; roformer recomputed for the grid
    rows = _jsonl(out / "results.jsonl")
    assert sum(r["system"] == "roformer" for r in rows) == 1    # not scored twice
    assert len(_jsonl(out / "hq_grid.jsonl")) == 1
    again = run_eval(EvalOptions(eval_sets / "mine", out, resolve("local"), songs=["band-split"]), cfg, reg)
    assert again["ok"] == 0 and again["resumed"] == 4
    assert len(done_keys(out)) == 4
    # a damaged last line (killed mid-write) is ignored
    with (out / "results.jsonl").open("a") as f:
        f.write('{"song": "band-split", "sys')
    assert len(done_keys(out)) == 4
    with pytest.raises(ValueError):
        run_eval(EvalOptions(eval_sets / "mine", out, resolve("mix"), songs=["nope"]), cfg, reg)


def test_sam_unavailable_disables_sam_systems(eval_sets, cfg, tmp_path):
    out = tmp_path / "out"
    counts = run_eval(EvalOptions(eval_sets / "mine", out, resolve("mix,split_oracle")), cfg,
                      Registry(cfg, fake=False, sam_backend="none"))
    rows = _jsonl(out / "results.jsonl")
    errors = [r for r in rows if r["status"] == "error"]
    assert counts["ok"] == 3 and len(errors) == 1 and "SAM" in errors[0]["error"]   # only band-split applies
    text = report.build_report(report.load_results([out]))
    assert "## Failures" in text and "split_oracle" in text


def test_merge_folders_last_wins(eval_sets, cfg, tmp_path):
    reg = Registry(cfg, fake=True)
    a, b = tmp_path / "a", tmp_path / "b"
    run_eval(EvalOptions(eval_sets / "mine", a, resolve("mix,roformer")), cfg, reg)
    run_eval(EvalOptions(eval_sets / "mine", b, resolve("mix,demucs")), cfg, reg)
    run_eval(EvalOptions(eval_sets / "moisesdb", tmp_path / "c", resolve("mix,roformer")), cfg, reg)
    res = report.load_results([a, b, tmp_path / "c"])
    assert res.overridden == 3                                   # "mix" on the 3 mine songs appears twice
    systems = {(r["set"], r["system"]) for r in res.runs}
    assert {("mine", "roformer"), ("mine", "demucs"), ("moisesdb", "roformer")} <= systems
    text = report.build_report(res)
    assert "moisesdb/" in text and "mine/" in text
    with pytest.raises(FileNotFoundError):
        report.load_results([tmp_path / "missing"])


def test_cli_end_to_end(tmp_path, capsys):
    raw, setdir, out = tmp_path / "raw", tmp_path / "set", tmp_path / "out"
    assert main(["synth", str(raw), "--seconds", "2"]) == 0
    assert main(["prepare", "moisesdb", str(raw / "moisesdb"), "--list"]) == 0
    assert "score the acoustic/electric split" in capsys.readouterr().out
    assert main(["prepare", "moisesdb", str(raw / "moisesdb"), "--out", str(setdir), "--limit", "2",
                 "--excerpt", "1"]) == 0
    assert main(["prepare", "moisesdb", str(raw / "moisesdb"), "--out", str(setdir)]) == 2   # not empty
    assert main(["run", str(setdir), "--out", str(out), "--fake", "--systems", "local,split",
                 "--sam-override", 'output_mode="raw"']) == 0
    rows = _jsonl(out / "results.jsonl")
    assert {r["tag"] for r in rows} == {"output_mode=raw"}
    assert (out / "report.md").is_file()
    assert main(["report", str(out), "--dest", str(tmp_path / "rep")]) == 0
    assert (tmp_path / "rep" / "report.md").is_file()
    assert main(["run", str(tmp_path / "nothing"), "--fake"]) == 2


def test_parse_overrides():
    assert parse_overrides(["chunk_s=30", 'output_mode="raw"', "predict_spans=true", "x=plain"]) == {
        "chunk_s": 30, "output_mode": "raw", "predict_spans": True, "x": "plain"}
    with pytest.raises(SystemExit):
        parse_overrides(["novalue"])
