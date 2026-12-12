"""Chords: segment building (pure), the queue, the API and the worker (stand-in model)."""

from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
from app import chords
from app.chords.segments import build_segments, silent_frames

SR = 22050
HOP = 512


def segments(posterior, decoded, silent=None, names=("N", "C:maj", "C:maj7", "A:min"), triads=(0, 1, 1, 2)):
    posterior = np.array(posterior, dtype=float)
    silent = np.zeros(len(posterior), dtype=bool) if silent is None else np.array(silent)
    return build_segments(list(names), np.array(triads), posterior, np.array(decoded), silent, 1.0,
                          float(len(posterior)))


def test_levels():
    sure = segments([[0, 0.9, 0.05, 0.05]] * 2, [1, 1])
    assert sure == [{"start": 0.0, "end": 2.0, "kind": "chord", "chord": "C:maj", "score": 0.9,
                     "triad_score": 0.95, "level": "high", "alt": {"chord": "C:maj7", "score": 0.05}}]
    # the extension is uncertain, but it is clearly some C major
    assert segments([[0, 0.5, 0.45, 0.05]], [1])[0]["level"] == "medium"
    shaky = segments([[0.1, 0.4, 0.1, 0.4]], [1])[0]
    assert (shaky["level"], shaky["alt"]["chord"]) == ("low", "A:min")


def test_no_chord_and_silence():
    out = segments([[0.8, 0.2, 0, 0]] * 4, [0, 0, 0, 0], silent=[False, False, True, True])
    assert [(s["kind"], s["chord"]) for s in out] == [("none", None), ("silent", None)]
    assert "score" not in out[1]


def test_short_gaps_are_not_silence():
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(SR * 6) / SR)
    tone[SR : SR + SR // 3] = 0            # a rest between strums
    tone[3 * SR : 5 * SR] = 0              # the guitar drops out
    quiet = silent_frames(tone, SR, HOP, tone.size // HOP)
    at = lambda s: bool(quiet[int(s * SR / HOP)])  # noqa: E731
    assert [at(0.5), at(1.15), at(4.0), at(5.5)] == [False, False, True, False]


def test_saved_result_of_another_version_is_ignored(tmp_path):
    path = tmp_path / "chords.json"
    assert chords.load(path) is None
    chords.save({"format": chords.FORMAT, "version": chords.VERSION - 1, "segments": []}, path)
    assert chords.load(path) is None
    path.write_text("not json")
    assert chords.load(path) is None


def done_job(client, worker, song):
    with song.open("rb") as fh:
        job = client.post("/api/jobs", files={"file": (song.name, fh)}).json()
    worker.run_once()
    return job["id"]


def test_ask_compute_cache(client, worker, song_mp3, monkeypatch):
    job_id = done_job(client, worker, song_mp3)
    url = f"/api/jobs/{job_id}/chords"
    assert client.get(url).json() == {"status": "none", "available": True, "error": None, "result": None}
    assert worker.run_once() is False      # nothing is computed until asked
    assert client.post(url).json()["status"] == "queued"
    assert worker.run_once() is True
    body = client.get(url).json()
    assert body["status"] == "done" and body["result"]["fake"] is True
    assert body["result"]["segments"][0]["chord"] == "C:maj"
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"

    monkeypatch.setattr(chords, "analyze", lambda *a, **k: pytest.fail("computed twice"))
    assert client.post(url).json()["status"] == "done"
    assert worker.run_once() is False


def test_failure_leaves_the_song_alone(client, worker, song_mp3, monkeypatch):
    job_id = done_job(client, worker, song_mp3)
    url = f"/api/jobs/{job_id}/chords"

    def boom(*a, **k):
        raise RuntimeError("no luck")

    monkeypatch.setattr(chords, "analyze", boom)
    client.post(url)
    worker.run_once()
    body = client.get(url).json()
    assert body["status"] == "error" and "no luck" in body["error"]
    assert client.get(f"/api/jobs/{job_id}/stems/guitar.wav").status_code == 200
    assert client.post(url).json()["status"] == "queued"   # try again


def test_interrupted_chords_are_reported(client, worker, song_mp3):
    job_id = done_job(client, worker, song_mp3)
    client.post(f"/api/jobs/{job_id}/chords")
    worker.store.claim_chords()
    worker.recover()
    assert client.get(f"/api/jobs/{job_id}/chords").json()["status"] == "error"


def test_refused_before_done_and_when_not_installed(client, worker, song_mp3, monkeypatch, settings):
    with song_mp3.open("rb") as fh:
        job_id = client.post("/api/jobs", files={"file": ("a.mp3", fh)}).json()["id"]
    assert client.post(f"/api/jobs/{job_id}/chords").status_code == 409
    worker.run_once()
    monkeypatch.setattr(chords, "available", lambda *, fake: False)
    response = client.post(f"/api/jobs/{job_id}/chords")
    assert response.status_code == 409 and response.json()["detail"]["code"] == "not_installed"


def test_the_api_does_not_import_the_model():
    code = "import sys, app.api; assert not {'torch', 'lv_chordia', 'librosa'} & set(sys.modules)"
    import subprocess

    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": "backend", "PATH": ""})


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("lv_chordia") is None, reason="the chords extra is not installed")
def test_real_model_names_a_synthetic_chord(tmp_path):
    """The shipped weights on a plain C major triad with harmonics, then silence."""
    import soundfile as sf

    t = np.arange(SR * 6) / SR
    tone = sum(np.sin(2 * np.pi * f * h * t) / h for f in (130.81, 164.81, 196.0, 261.63) for h in (1, 2, 3))
    audio = np.concatenate([0.1 * tone, np.zeros(SR * 3)]).astype(np.float32)
    path = tmp_path / "guitar.wav"
    sf.write(path, audio, SR)
    out = chords.analyze(path, fake=False)["segments"]
    longest = max((s for s in out if s["kind"] == "chord"), key=lambda s: s["end"] - s["start"])
    assert longest["chord"].startswith("C:maj") and longest["end"] - longest["start"] > 4
    assert out[-1]["kind"] == "silent"


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("lv_chordia") is None, reason="the chords extra is not installed")
def test_convolving_in_blocks_changes_nothing(monkeypatch):
    import torch
    from app.chords import recognizer

    conv = torch.nn.Conv2d(2, 3, (3, 3), padding=(1, 1))
    x = torch.randn(1, 2, 53, 7)
    with torch.inference_mode():
        expected = conv(x)
        monkeypatch.setattr(recognizer, "BLOCK_FRAMES", 10)
        recognizer.convolve_in_blocks(conv)
        assert torch.allclose(conv(x), expected, atol=1e-6)
