"""What the app knows about its model: the config, what is missing, and what gets downloaded."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace

from app.api import create_app
from app.config import REPO_ROOT
from fastapi.testclient import TestClient

GUITAR_MODEL = "roformer_guitar_becruily"


def test_missing_weights_are_reported(settings, cfg, tmp_path):
    empty = replace(cfg, root=tmp_path)   # no weights here
    assert empty.missing_weights() == [GUITAR_MODEL]
    with TestClient(create_app(replace(settings, fake=False), empty)) as c:
        assert c.get("/api/models").json()["missing_weights"] == [GUITAR_MODEL]


def test_fetch_models_downloads_the_guitar_model(monkeypatch, capsys, cfg, tmp_path):
    spec = importlib.util.spec_from_file_location("fetch_models", REPO_ROOT / "scripts" / "fetch_models.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fetch_models", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_config", lambda *a, **k: replace(cfg, root=tmp_path))
    monkeypatch.setattr(module, "download_hf", lambda url, dest: (dest.parent.mkdir(parents=True, exist_ok=True),
                                                                  dest.write_bytes(b"x")))
    monkeypatch.setattr(sys, "argv", ["fetch_models.py"])
    assert module.main() == 0
    assert GUITAR_MODEL in capsys.readouterr().out
    assert (tmp_path / "models" / "manifest.json").is_file()


def test_cli_separate(cfg, song_mp3, tmp_path):
    from app import cli

    assert cli.main(["separate", "--fake", "--mp3", "--zip", "--out", str(tmp_path), str(song_mp3)]) == 0
    out = tmp_path / "test_song"
    assert sorted(p.name for p in out.glob("*.wav")) == ["guitar.wav", "rest.wav"]
    assert (tmp_path / "test_song.zip").is_file()
