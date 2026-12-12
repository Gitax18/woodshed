from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from app.evaluation import sets, synthetic
from app.evaluation.metrics import level_db

SR = 44100


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    root = tmp_path_factory.mktemp("raw")
    synthetic.write_fake_moisesdb(root / "moisesdb", seconds=4.0)
    synthetic.write_fake_mine(root / "mine", seconds=4.0)
    return root


def test_classify_guitar_types():
    assert sets.classify_guitar_type("clean electric guitar") == "electric"
    assert sets.classify_guitar_type("Distorted_Electric_Guitar") == "electric"
    assert sets.classify_guitar_type("acoustic guitar") == "acoustic"
    assert sets.classify_guitar_type("lap steel guitar or slide guitar") == "ambiguous"
    assert sets.classify_guitar_type("12-string thing") == "unknown"


def test_moisesdb_candidates_and_selection(raw):
    songs = sets.find_moisesdb(raw / "moisesdb")             # provider folder is found one level down
    assert len(songs) == 5
    cands = sets.moisesdb_candidates(songs)
    assert len(cands) == 4                                    # the song without guitar is not a candidate
    chosen = sets.select_moisesdb(songs, limit=2)
    assert chosen[0].title.endswith("Electric and acoustic")  # split-scorable songs first
    pinned = sets.select_moisesdb(songs, ids=[songs[3].id])
    assert [s.id for s in pinned] == [songs[3].id]
    with pytest.raises(sets.EvalSetError):
        sets.select_moisesdb(songs, ids=["nope"])


def test_prepare_moisesdb_refs_and_partition(raw, tmp_path):
    metas = sets.prepare_moisesdb(raw / "moisesdb", tmp_path / "set", limit=10)
    by_title = {m["title"].split(" - ")[1]: m for m in metas}
    assert by_title["Electric and acoustic"]["refs"] == {
        "guitar": "present", "electric_guitar": "present", "acoustic_guitar": "present", "ukulele": "absent"}
    assert by_title["Distorted only"]["refs"]["acoustic_guitar"] == "absent"
    assert by_title["Slide"]["refs"]["electric_guitar"] == "unknown"          # lap steel: split not scored
    assert by_title["Plucked"]["refs"]["ukulele"] == "unknown"                # "banjo, mandolin, ukulele, harp"
    assert "CC BY-NC-SA" in by_title["Slide"]["license"]
    tracks = sets.load_set(tmp_path / "set")
    t = next(t for t in tracks if "electric-and-acoustic" in t.name)
    mix, refs = t.load()
    assert set(refs) == {"guitar", "electric_guitar", "acoustic_guitar", "ukulele", "rest"}
    # the stems add back up to the mix (to FLAC 24-bit precision)
    assert np.max(np.abs(refs["guitar"] + refs["rest"] - mix)) < 1e-6
    assert np.max(np.abs(refs["electric_guitar"] + refs["acoustic_guitar"] - refs["guitar"])) < 1e-5
    assert not refs["ukulele"].any()


def test_prepare_moisesdb_warns_on_unknown_types(raw, tmp_path, caplog):
    src = tmp_path / "db"
    synthetic.write_fake_moisesdb(src, seconds=2.0)
    p = min(src.glob("*/*/data.json"))          # the first song (it has guitars); glob order varies by filesystem
    data = json.loads(p.read_text())
    gtr = next(s for s in data["stems"] if s["stemName"] == "guitar")
    gtr["tracks"][0]["trackType"] = "baritone weirdness"
    p.write_text(json.dumps(data))
    with caplog.at_level(logging.WARNING):
        song = sets.load_moisesdb_song(next(s for s in sets.find_moisesdb(src) if s.dir == p.parent))
    assert "baritone weirdness" in caplog.text
    assert song.status["electric_guitar"] == "unknown"


def test_prepare_mine_levels_and_rules(raw, tmp_path):
    metas = {m["name"]: m for m in sets.prepare_mine(raw / "mine", tmp_path / "set")}
    assert metas["band-split"]["refs"]["ukulele"] == "absent"
    assert metas["strum-and-uke"]["refs"] == {"guitar": "present", "electric_guitar": "unknown",
                                               "acoustic_guitar": "unknown", "ukulele": "present"}
    assert metas["strum-and-uke"]["levels_db"] == {"ukulele": -3.0, "backing": 2.0}
    assert metas["uke-solo"]["refs"]["guitar"] == "absent"
    for t in sets.load_set(tmp_path / "set"):
        mix, refs = t.load()
        lvl = level_db(mix)
        assert lvl == pytest.approx(-20.0, abs=0.1) or np.max(np.abs(mix)) == pytest.approx(10 ** (-1 / 20), abs=1e-3)
        parts = refs["guitar"] + refs.get("ukulele", 0) + refs["rest"]
        assert np.max(np.abs(parts - mix)) < 1e-6


def test_prepare_mine_rejects_bad_layouts(tmp_path):
    bad = tmp_path / "bad" / "song"
    sets.write_wav(bad / "drums.wav", np.zeros((2, SR), np.float32), SR)
    with pytest.raises(sets.EvalSetError, match="unknown stem name"):
        sets.prepare_mine(tmp_path / "bad", tmp_path / "out")
    both = tmp_path / "both" / "song"
    for name in ("guitar", "electric_guitar", "backing"):
        sets.write_wav(both / f"{name}.wav", np.zeros((2, SR), np.float32), SR)
    with pytest.raises(sets.EvalSetError, match="not both"):
        sets.prepare_mine(tmp_path / "both", tmp_path / "out2")
    with pytest.raises(sets.EvalSetError):
        sets.load_set(tmp_path / "missing")


def test_choose_excerpt_picks_where_both_parts_play():
    n = 10 * SR
    a, b = np.zeros((2, n)), np.zeros((2, n))
    a[:, 0:7 * SR] = 1.0          # part A plays 0–7 s
    b[:, 4 * SR:] = 1.0           # part B plays 4–10 s
    start = sets.choose_excerpt([a, b], 3 * SR)
    assert 4 * SR <= start <= 4 * SR + SR // 2
    assert sets.choose_excerpt([a], 20 * SR) == 0


def test_excerpt_written_and_gain(raw, tmp_path):
    metas = sets.prepare_mine(raw / "mine", tmp_path / "set", excerpt_s=2.0)
    assert all(m["duration_s"] == pytest.approx(2.0) and m["excerpt"]["length_s"] == 2.0 for m in metas)
    assert sets.level_gain(np.full((2, 10), 0.5), None) == 1.0
    assert sets.level_gain(np.full((2, 10), 2.0), None) == pytest.approx(10 ** (-1 / 20) / 2.0)
