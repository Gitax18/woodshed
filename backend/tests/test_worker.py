from __future__ import annotations

import os
import shutil
import time
from dataclasses import replace

from app.api.common import job_view
from app.jobs.layout import JobPaths


def queue(worker, song, job_id="job000001", options=None, filename="Test Song.mp3"):
    paths = JobPaths.for_job(worker.settings.jobs_dir, job_id)
    paths.root.mkdir(parents=True)
    if song is not None:
        shutil.copy(song, paths.input(".mp3"))
    worker.store.create(job_id, options=options or {"guitar": True, "ukulele": True, "split": True},
                        source="upload", filename=filename)
    return paths


def test_job_done(worker, song_mp3):
    paths = queue(worker, song_mp3)
    assert worker.run_once() is True
    job = worker.store.get("job000001")
    assert job["status"] == "done" and job["progress"] == 1 and job["error"] is None
    stems = [s["name"] for s in job["result"]["stems"]]
    assert stems == ["guitar", "electric_guitar", "acoustic_guitar", "ukulele", "rest"]
    for name in stems:
        assert paths.stem(name, "wav").is_file() and paths.stem(name, "mp3").is_file() and paths.peaks(name).is_file()
    assert job["result"]["source"]["file"] == "Test Song.mp3" and job["result"]["environment"] == {"test": True}
    assert job["duration_s"] == job["result"]["source"]["duration_s"]
    assert worker.run_once() is False   # queue empty


def test_progress_is_recorded(worker, song_mp3):
    queue(worker, song_mp3)
    seen = []
    original = worker.store.set_progress

    def spy(job_id, progress, stage):
        seen.append((progress, stage))
        return original(job_id, progress, stage)

    worker.store.set_progress = spy
    worker.run_once()
    fracs = [p for p, _ in seen]
    assert fracs == sorted(fracs) and fracs[0] == 0 and fracs[-1] == 1.0
    stages = [s for _, s in seen]
    assert stages[0] == "decoding" and "encoding" in stages and stages[-1] == "done"


def test_bad_input_fails_with_log(worker, tmp_path):
    bad = tmp_path / "x.mp3"
    bad.write_bytes(b"\x00" * 5000)
    paths = queue(worker, bad)
    worker.run_once()
    job = worker.store.get("job000001")
    assert job["status"] == "error" and job["error"]
    assert "Traceback" in paths.log.read_text()
    assert sorted(p.name for p in paths.root.iterdir()) == ["input.mp3", "worker.log"]


def test_missing_input_and_bad_options(worker, song_mp3):
    queue(worker, None)
    worker.run_once()
    assert "missing" in worker.store.get("job000001")["error"]
    queue(worker, song_mp3, job_id="job000002", options={"guitar": False, "split": True})
    worker.run_once()
    assert "at least one target" in worker.store.get("job000002")["error"]


def test_cancel_while_running(worker, song_mp3):
    paths = queue(worker, song_mp3)
    make_writer = worker._progress_writer

    def cancelling_writer(job_id):
        write = make_writer(job_id)
        calls = {"n": 0}

        def wrapped(frac, stage):
            calls["n"] += 1
            if calls["n"] == 3:
                worker.store.request_cancel(job_id)   # what POST /cancel does, mid-run
            write(frac, stage)

        return wrapped

    worker._progress_writer = cancelling_writer
    worker.run_once()
    assert worker.store.get("job000001")["status"] == "cancelled"
    assert [p.name for p in paths.root.iterdir()] == ["input.mp3"]


def test_stop_puts_job_back(worker, song_mp3):
    queue(worker, song_mp3)
    worker.stop_event.set()
    worker.run_once()
    job = worker.store.get("job000001")
    assert job["status"] == "queued" and job["attempts"] == 0


def test_sweep(worker, song_mp3):
    worker.settings = replace(worker.settings, ttl_hours=24)
    now = time.time()
    old = queue(worker, song_mp3, job_id="oldjob01")
    worker.store.claim_next()
    worker.store.finish("oldjob01", {"stems": []}, now=now - worker.settings.ttl_s - 10)
    fresh = queue(worker, song_mp3, job_id="newjob01")
    orphan_old = worker.settings.jobs_dir / "orphan01"
    orphan_new = worker.settings.jobs_dir / "orphan02"
    for d in (orphan_old, orphan_new):
        d.mkdir()
    os.utime(orphan_old, (now - 7200, now - 7200))
    (worker.settings.jobs_dir / "not-a-job!").mkdir()
    removed = worker.sweep(now=now)
    assert sorted(removed) == ["oldjob01", "orphan01"]
    assert not old.root.exists() and fresh.root.exists() and orphan_new.exists()
    assert worker.store.all_ids() == {"newjob01"}


def test_run_forever_stops(worker, song_mp3):
    import threading

    queue(worker, song_mp3)
    t = threading.Thread(target=worker.run_forever)
    t.start()
    deadline = time.time() + 30
    while worker.store.get("job000001")["status"] != "done" and time.time() < deadline:
        time.sleep(0.05)
    worker.stop_event.set()
    t.join(timeout=10)
    assert not t.is_alive() and worker.store.get("job000001")["status"] == "done"


def test_songs_are_kept_when_ttl_is_zero(worker, song_mp3):
    worker.settings = replace(worker.settings, ttl_hours=0)
    paths = queue(worker, song_mp3, job_id="keepjob1")
    worker.store.claim_next()
    worker.store.finish("keepjob1", {"stems": []}, now=1.0)
    queue(worker, song_mp3, job_id="keepjob2")
    assert worker.sweep(now=time.time() + 10 * 365 * 86400) == []
    assert paths.root.exists() and worker.store.all_ids() == {"keepjob1", "keepjob2"}
    assert job_view(worker.store.get("keepjob1"), worker.settings)["expires_at"] is None
