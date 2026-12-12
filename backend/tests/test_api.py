from __future__ import annotations

import io
import json
import threading
import time
import zipfile
from dataclasses import replace

import pytest
from app.api import create_app
from fastapi.testclient import TestClient

from .conftest import ffmpeg_tone


def upload(client, song):
    with open(song, "rb") as f:
        return client.post("/api/jobs", files={"file": (song.name, f, "audio/mpeg")})


def read_events(client, job_id):
    events = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        event = None
        for line in resp.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                events.append((event, json.loads(line[6:])))
    return events


def test_health_and_models(client):
    assert client.get("/api/health").json() == {"ok": True, "fake": True}
    models = client.get("/api/models").json()
    assert models["fake"] is True and models["missing_weights"] == [] and models["limits"]["max_upload_mb"] == 100


def test_upload_process_serve_delete(client, worker, song_mp3, settings):
    resp = upload(client, song_mp3)
    assert resp.status_code == 201, resp.text
    job = resp.json()
    assert job["status"] == "queued" and job["filename"] == "test song.mp3" and job["duration_s"] == pytest.approx(3, 0.1)
    assert client.get(f"/api/jobs/{job['id']}/stems/guitar.wav").status_code == 409   # not done yet

    assert worker.run_once()
    job = client.get(f"/api/jobs/{job['id']}").json()
    assert job["status"] == "done" and [s["name"] for s in job["stems"]] == ["guitar", "rest"]
    assert job["result"]["fake"] is True
    assert [j["id"] for j in client.get("/api/jobs").json()["jobs"]] == [job["id"]]

    stem = job["stems"][0]
    wav = client.get(stem["wav_url"])
    assert wav.status_code == 200 and wav.headers["content-type"] == "audio/wav" and wav.content[:4] == b"RIFF"
    part = client.get(stem["wav_url"], headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.content == wav.content[100:200]
    assert client.get(stem["mp3_url"]).headers["content-type"] == "audio/mpeg"
    peaks = client.get(stem["peaks_url"]).json()
    assert peaks["version"] == 1 and len(peaks["peaks"][0]) > 200
    assert client.get(f"/api/jobs/{job['id']}/stems/split.wav").status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/stems/drums.wav").status_code == 404
    assert client.get(f"/api/jobs/{job['id']}/stems/..%2Fjob.json").status_code == 404

    for fmt in ("wav", "mp3"):
        resp = client.get(job["downloads"][fmt])
        assert resp.status_code == 200 and "test_song-stems" in resp.headers["content-disposition"]
        names = sorted(zipfile.ZipFile(io.BytesIO(resp.content)).namelist())
        assert names == sorted(f"test_song/{n}" for n in
                               ["job.json", *(f"{s}.{fmt}" for s in ("guitar", "rest")),
                                *(f"{s}.peaks.json" for s in ("guitar", "rest"))])
    assert (settings.jobs_dir / job["id"] / "download-wav.zip").is_file()   # cached
    assert client.get(f"/api/jobs/{job['id']}/download.zip?format=flac").status_code == 422

    events = read_events(client, job["id"])
    assert events == [("done", client.get(f"/api/jobs/{job['id']}").json())]

    assert client.delete(f"/api/jobs/{job['id']}").status_code == 204
    assert not (settings.jobs_dir / job["id"]).exists()
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 404


def test_sse_progress_then_done(client, worker, song_mp3):
    job_id = upload(client, song_mp3).json()["id"]

    def run():
        time.sleep(0.2)
        worker.run_once()

    t = threading.Thread(target=run)
    t.start()
    events = read_events(client, job_id)
    t.join()
    kinds = [e for e, _ in events]
    assert kinds[-1] == "done" and set(kinds[:-1]) == {"progress"} and len(kinds) >= 3
    fracs = [d["progress"] for e, d in events if e == "progress"]
    assert fracs == sorted(fracs)
    assert events[0][1]["status"] == "queued"
    assert events[-1][1]["stems"][1]["name"] == "rest"


def test_cancel(client, worker, song_mp3):
    job_id = upload(client, song_mp3).json()["id"]
    assert client.post(f"/api/jobs/{job_id}/cancel").json()["status"] == "cancelled"
    assert read_events(client, job_id) == [("cancelled", {})]
    assert worker.run_once() is False
    assert client.delete(f"/api/jobs/{job_id}").status_code == 204


def test_delete_running_is_409(client, worker, song_mp3):
    job_id = upload(client, song_mp3).json()["id"]
    worker.store.claim_next()
    resp = client.delete(f"/api/jobs/{job_id}")
    assert resp.status_code == 409 and resp.json()["detail"]["code"] == "job_running"
    assert client.post(f"/api/jobs/{job_id}/cancel").json()["cancel_requested"] is True


def test_failed_job_event(client, worker, tmp_path):
    bad = tmp_path / "bad.mp3"
    ffmpeg_tone(bad, 2.0, ["-c:a", "libmp3lame"])
    job_id = upload(client, bad).json()["id"]
    (worker.settings.jobs_dir / job_id / "input.mp3").write_bytes(b"\x00" * 100)  # corrupt it after upload
    worker.run_once()
    events = read_events(client, job_id)
    assert events[0][0] == "error" and events[0][1]["message"]
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "error"


def test_upload_rejections(settings, cfg, tmp_path, song_mp3):
    def client_with(**overrides):
        return TestClient(create_app(replace(settings, **overrides), cfg))

    small = client_with(max_upload_bytes=10_000)
    resp = small.post("/api/jobs", files={"file": ("big.mp3", b"\x00" * (2 * 1024 * 1024), "audio/mpeg")})
    assert resp.status_code == 413 and resp.json()["detail"]["code"] == "too_large"   # by Content-Length
    resp = upload(small, song_mp3)                                                     # by counting bytes
    assert resp.status_code == 413 and resp.json()["detail"]["code"] == "too_large"

    c = client_with()
    aiff = ffmpeg_tone(tmp_path / "a.aiff", 1.0, ["-f", "aiff"])
    resp = c.post("/api/jobs", files={"file": ("a.aiff", aiff.read_bytes(), "audio/aiff")})
    assert resp.status_code == 415 and resp.json()["detail"]["code"] == "unsupported"
    resp = c.post("/api/jobs", files={"file": ("x.mp3", b"garbage" * 100, "audio/mpeg")})
    assert resp.status_code == 422 and resp.json()["detail"]["code"] in ("corrupt", "unsupported", "no_audio")

    short = client_with(max_duration_s=1.0)
    resp = upload(short, song_mp3)
    assert resp.status_code == 422 and resp.json()["detail"]["code"] == "too_long"
    resp = c.post("/api/jobs", data={"name": "x"})
    assert resp.status_code == 422 and resp.json()["detail"]["code"] == "bad_request"
    assert list(settings.jobs_dir.iterdir()) == []


def test_bad_job_ids(client):
    for path in ("/api/jobs/short", "/api/jobs/" + "a" * 40, "/api/jobs/abc$defgh/events"):
        assert client.get(path).status_code == 404


def test_frontend_spa_fallback(settings, cfg, tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>")
    (dist / "assets" / "app-1234.js").write_text("console.log(1)")
    (dist / "favicon.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("no")
    c = TestClient(create_app(settings, cfg, frontend_dir=dist))
    assert "id=root" in c.get("/").text
    assert "id=root" in c.get("/jobs/abcdefgh1234").text            # client-side route survives a reload
    js = c.get("/assets/app-1234.js")
    assert js.text == "console.log(1)" and "immutable" in js.headers["cache-control"]
    assert c.get("/favicon.svg").headers["cache-control"] == "no-cache"
    assert "id=root" in c.get("/../secret.txt").text                 # never escapes dist
    assert "id=root" in c.get("/%2e%2e/secret.txt").text
    assert c.get("/api/nope").json()["detail"]["code"] == "not_found"
    assert c.get("/api/health").json()["ok"] is True                 # API routes still win
    assert c.post("/jobs/x").status_code == 405


def test_retry_a_failed_job_without_uploading_again(client, worker, song_mp3):
    job_id = upload(client, song_mp3).json()["id"]
    assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409   # still queued
    assert worker.store.claim_next()["id"] == job_id
    worker.store.fail(job_id, "boom")

    resp = client.post(f"/api/jobs/{job_id}/retry")
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "queued" and resp.json()["error"] is None and resp.json()["progress"] == 0
    assert worker.run_once()
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"
    assert client.post(f"/api/jobs/{job_id}/retry").status_code == 409   # nothing to retry
