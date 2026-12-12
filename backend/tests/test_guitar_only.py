"""The default config is guitar only (DECISIONS D42): two stems, parked options refused everywhere."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace

import pytest
from app import cli
from app.api import create_app
from app.config import REPO_ROOT, load_config
from app.pipeline import PipelineOptions
from app.worker import Worker
from fastapi.testclient import TestClient

GUITAR_MODEL = "roformer_guitar_becruily"
PARKED = ("ukulele", "split", "hq", "preclean")


@pytest.fixture
def guitar_cfg():
    return load_config()


@pytest.fixture
def app_client(settings, guitar_cfg):
    with TestClient(create_app(settings, guitar_cfg)) as c:
        yield c


def test_default_config_is_guitar_only(guitar_cfg):
    assert guitar_cfg.guitar_only and list(guitar_cfg.active_models) == [GUITAR_MODEL]
    assert PipelineOptions.from_config(guitar_cfg).output_stems == ["guitar", "rest"]
    experimental = load_config(profile="experimental")
    assert not experimental.guitar_only and "sam_base" in experimental.active_models


@pytest.mark.parametrize("option", PARKED)
def test_parked_options_are_refused(app_client, guitar_cfg, song_mp3, option):
    with pytest.raises(ValueError, match="guitar only"):
        PipelineOptions.from_config(guitar_cfg, **{option: True}).validate()
    with song_mp3.open("rb") as fh:
        resp = app_client.post("/api/jobs", files={"file": ("song.mp3", fh)}, data={option: "true"})
    assert resp.status_code == 422 and resp.json()["detail"]["code"] == "bad_options"
    assert cli.main(["separate", "--fake", f"--{option}", str(song_mp3)]) == 2


def test_models_endpoint(app_client):
    models = app_client.get("/api/models").json()
    assert models["guitar_only"] is True and models["options"]["guitar"]["available"] is True
    assert not any(models["options"][o]["available"] for o in PARKED)


def test_only_the_guitar_model_counts_as_missing(settings, guitar_cfg, tmp_path):
    cfg = replace(guitar_cfg, root=tmp_path)   # no weights here
    assert list(cli.missing_weights(cfg)) == [GUITAR_MODEL]
    c = TestClient(create_app(replace(settings, fake=False), cfg))
    assert c.get("/api/models").json()["missing_weights"] == [GUITAR_MODEL]


def test_upload_gives_guitar_and_rest(app_client, settings, guitar_cfg, song_mp3):
    with song_mp3.open("rb") as fh:
        job = app_client.post("/api/jobs", files={"file": ("song.mp3", fh)}).json()
    assert Worker(settings, guitar_cfg, env={}).run_once()
    done = app_client.get(f"/api/jobs/{job['id']}").json()
    assert done["status"] == "done" and [s["name"] for s in done["stems"]] == ["guitar", "rest"]


def test_fetch_models_gets_only_the_guitar_model(monkeypatch, capsys, guitar_cfg, tmp_path):
    spec = importlib.util.spec_from_file_location("fetch_models", REPO_ROOT / "scripts" / "fetch_models.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fetch_models", module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "load_config", lambda *a, **k: replace(guitar_cfg, root=tmp_path))
    monkeypatch.setattr(module, "download_hf", lambda url, dest: (dest.parent.mkdir(parents=True, exist_ok=True),
                                                                  dest.write_bytes(b"x")))
    monkeypatch.setattr(sys, "argv", ["fetch_models.py"])
    assert module.main() == 0
    out = capsys.readouterr().out
    assert GUITAR_MODEL in out and "demucs" not in out and "vocals" not in out
