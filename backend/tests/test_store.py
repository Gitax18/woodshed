from __future__ import annotations

import sqlite3
import threading

from app.db import connect
from app.jobs.store import JobStore


def make(store: JobStore, n: int, start: float = 1000.0, prefix: str = "job") -> list[str]:
    return [store.create(f"{prefix}{i:05d}", options={"guitar": True}, source="upload", filename=f"s{i}.mp3",
                         now=start + i)["id"] for i in range(n)]


def test_create_get_and_schema_version(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    job = store.create("abcdefgh", options={"guitar": True, "split": False}, source="upload", filename="a.mp3")
    assert job["status"] == "queued" and job["options"] == {"guitar": True, "split": False}
    assert job["result"] is None and job["cancel_requested"] is False and job["attempts"] == 0
    imported = store.create("ijklmnop", options={}, source="import", filename="b", status="done", result={"x": 1})
    assert imported["progress"] == 1 and imported["finished_at"] and imported["result"] == {"x": 1}
    JobStore(tmp_path / "db.sqlite3")   # re-opening doesn't re-run migrations
    conn = connect(tmp_path / "db.sqlite3")
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    try:
        conn.execute("UPDATE jobs SET status = 'bogus'")
        raise AssertionError("CHECK constraint missing")
    except sqlite3.IntegrityError:
        pass


def test_claim_is_fifo_and_atomic(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    ids = make(store, 30)
    first = store.claim_next()
    assert first["id"] == ids[0] and first["status"] == "running" and first["attempts"] == 1
    claimed: list[str] = [first["id"]]
    lock = threading.Lock()

    def claimer():
        while (job := store.claim_next()) is not None:
            with lock:
                claimed.append(job["id"])

    threads = [threading.Thread(target=claimer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(ids) and len(set(claimed)) == len(ids)
    assert store.claim_next() is None


def test_progress_cancel_finish_fail(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    a, b, c = make(store, 3)
    assert store.set_progress(a, 0.5, "guitar") is False   # not running yet: ignored
    assert store.get(a)["progress"] == 0
    store.claim_next()
    assert store.set_progress(a, 1.7, "guitar") is False
    assert store.get(a)["progress"] == 1.0 and store.get(a)["stage"] == "guitar"
    assert store.request_cancel(a)["cancel_requested"] is True
    assert store.set_progress(a, 0.6, "guitar") is True
    store.mark_cancelled(a)
    assert store.get(a)["status"] == "cancelled"
    assert store.request_cancel(b)["status"] == "cancelled"   # queued: cancelled at once
    store.claim_next()
    store.fail(c, "x" * 1000)
    assert store.get(c)["status"] == "error" and len(store.get(c)["error"]) == 500
    d = make(store, 1, start=5000, prefix="late")[0]
    store.claim_next()
    store.finish(d, {"stems": []}, duration_s=3.0)
    job = store.get(d)
    assert job["status"] == "done" and job["result"] == {"stems": []} and job["duration_s"] == 3.0
    assert store.request_cancel(d)["status"] == "done"       # finished jobs are left alone


def test_delete_running_refused(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    a, b = make(store, 2)
    store.claim_next()
    assert store.delete(a) == "running"
    assert store.delete(b) == "deleted"
    assert store.delete(b) == "missing"
    assert store.all_ids() == {a}


def test_release_and_recover(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    a, b = make(store, 2)
    store.claim_next()
    store.release(a)
    assert store.get(a)["status"] == "queued" and store.get(a)["attempts"] == 0
    store.claim_next()                  # a again, attempt 1
    store.claim_next()                  # b, attempt 1
    requeued, failed = store.recover_on_startup()
    assert sorted(requeued) == [a, b] and failed == []
    store.claim_next()
    store.claim_next()                  # both on attempt 2 now
    requeued, failed = store.recover_on_startup()
    assert requeued == [] and sorted(failed) == [a, b]
    assert "twice" in store.get(a)["error"]


def test_expired(tmp_path):
    store = JobStore(tmp_path / "db.sqlite3")
    done, failed, running, stale_queued = make(store, 4, start=0)
    fresh_queued = make(store, 1, start=1000, prefix="new")[0]
    store.claim_next()
    store.finish(done, {}, now=100)
    store.claim_next()
    store.fail(failed, "x", now=100)
    store.claim_next()
    assert store.get(running)["status"] == "running"
    ttl = 1000
    assert store.expired(ttl, now=1050) == [stale_queued]          # queued since t=3, never picked up
    assert sorted(store.expired(ttl, now=1101)) == sorted([done, failed, stale_queued])
    assert running not in store.expired(ttl, now=10**9) and fresh_queued in store.expired(ttl, now=10**9)
