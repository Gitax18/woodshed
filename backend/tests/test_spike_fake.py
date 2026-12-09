"""The M0 spike end to end with weight-free stand-ins: every run must succeed and write its stems."""

import importlib.util
import json
import sys

from app.config import REPO_ROOT

from .conftest import ffmpeg_tone


def load_spike():
    spec = importlib.util.spec_from_file_location("run_models", REPO_ROOT / "spike" / "run_models.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while the class is built
    spec.loader.exec_module(module)
    return module


def test_spike_fake_all_runs(tmp_path):
    song = ffmpeg_tone(tmp_path / "My Song (demo).mp3", 8.0, ["-c:a", "libmp3lame"])
    out = tmp_path / "out"
    spike = load_spike()
    code = spike.main(["--fake", "--runs", "all", "--out", str(out), "--sam-chunks", "3,20", str(song)])
    records = json.loads((out / "summary.json").read_text())
    assert code == 0, [r for r in records if r["status"] != "ok"]
    names = {r["run"] for r in records}
    assert {"guitar_roformer", "guitar_hq", "sam_ukulele_mask_c3", "ukulele_absorption", "pipeline_full"} <= names
    for r in records:
        run_dir = out / "My_Song_demo" / r["run"]
        assert all((run_dir / f"{stem}.wav").exists() for stem in r["stems"])
        assert r["rtf"] >= 0 and r["memory"]["rss_peak_mb"] > 0
    absorption = next(r for r in records if r["run"] == "ukulele_absorption")
    assert 0.0 <= absorption["notes"]["ukulele_energy_share_in_guitar_stem"] <= 1.0
    assert (out / "summary.md").read_text().count("\n") == len(records) + 2


def test_spike_list_runs(capsys):
    assert load_spike().main(["--list"]) == 0
    assert "pipeline_full" in capsys.readouterr().out
