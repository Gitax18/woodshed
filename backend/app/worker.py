"""The job worker: takes queued jobs from SQLite one at a time and separates them; then, when the player asks,
names the chords of a guitar stem.

    python -m app.worker            # run until Ctrl+C (make worker; make dev starts it with the API)
    python -m app.worker --fake     # weight-free stand-in models (also GI_FAKE=1)
    python -m app.worker --once     # process at most one job, then exit

One process holds the models (torch lives here, never in the API process). It also runs the sweeper:
jobs past the TTL and orphaned job folders are deleted every `[jobs] sweep_interval_s`.
Cancelling is cooperative: the progress callback sees the job's cancel flag and raises JobCancelled.
Ctrl+C / SIGTERM stops at the next progress tick and puts the running job back in the queue.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import signal
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from . import chords
from .audio.probe import AudioValidationError
from .config import AppConfig, load_config
from .jobs.layout import JobPaths, valid_job_id
from .jobs.runner import JobCancelled, process
from .jobs.store import Job, JobStore
from .pipeline import GUITAR
from .separators import Registry
from .settings import Settings

log = logging.getLogger("gi.worker")
ORPHAN_AGE_S = 3600.0     # job folders with no row, older than this, are leftovers (crashed upload, deleted row)


class WorkerStopping(Exception):
    """Raised from the progress callback when the worker was asked to stop."""


def short_error(err: BaseException) -> str:
    """One readable line for the job row (the traceback goes to worker.log)."""
    if isinstance(err, AudioValidationError):
        return str(err)
    text = f"{type(err).__name__}: {err}"
    if "out of memory" in text.lower() or isinstance(err, MemoryError):
        return "Ran out of memory while separating. Close other apps and try again, or try a shorter song."
    return f"Separation failed: {text}"[:300]


def clear_outputs(paths: JobPaths) -> None:
    """Delete everything a run wrote, but keep the uploaded input."""
    if not paths.root.is_dir():
        return
    for p in paths.root.iterdir():
        if p.name.startswith("input."):
            continue
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)


class Worker:
    def __init__(self, settings: Settings, cfg: AppConfig, registry: Registry | None = None,
                 env: dict[str, Any] | None = None):
        self.settings = settings
        self.cfg = cfg
        self.store = JobStore(settings.db_path)
        self.registry = registry or Registry(cfg, fake=settings.fake)
        self.env = env
        self.stop_event = threading.Event()
        self.last_sweep = 0.0

    # -- one job ---------------------------------------------------------------------------------
    def environment(self) -> dict[str, Any]:
        if self.env is None:
            from .cli import environment  # imports torch if installed: once per process, lazily

            self.env = environment()
        return self.env

    def run_once(self) -> bool:
        """Process the next queued job, else the next request for chords. Returns False if there was neither."""
        job = self.store.claim_next()
        if job is not None:
            self.process(job)
            return True
        job = self.store.claim_chords()
        if job is not None:
            self.find_chords(job)
            return True
        return False

    def find_chords(self, job: Job) -> None:
        """Name the chords of a finished job's guitar stem. A failure never touches the job or its stems."""
        job_id = job["id"]
        paths = JobPaths.for_job(self.settings.jobs_dir, job_id)
        try:
            stem = paths.stem(GUITAR, "wav")
            if not stem.is_file():
                raise FileNotFoundError("the guitar stem is missing")
            result = chords.analyze(stem, fake=self.settings.fake)
            chords.save(result, paths.chords)
        except Exception as err:  # noqa: BLE001 - this ends the request, not the worker
            log.warning("job %s: chords failed", job_id, exc_info=True)
            self.store.finish_chords(job_id, f"Finding chords failed: {type(err).__name__}: {err}"[:300])
        else:
            self.store.finish_chords(job_id)
            log.info("job %s: chords in %.1f s", job_id, result["elapsed_s"])

    def _progress_writer(self, job_id: str):
        interval = self.settings.progress_interval_s
        last = {"t": 0.0, "stage": None}

        def write(frac: float, stage: str) -> None:
            if self.stop_event.is_set():
                raise WorkerStopping()
            now = time.monotonic()
            if stage == last["stage"] and now - last["t"] < interval and frac < 1.0:
                return
            last["t"], last["stage"] = now, stage
            if self.store.set_progress(job_id, frac, stage):
                raise JobCancelled()

        return write

    def process(self, job: Job) -> None:
        job_id = job["id"]
        paths = JobPaths.for_job(self.settings.jobs_dir, job_id)
        started = time.monotonic()
        log.info("job %s: start (%s)", job_id, job["filename"])
        try:
            song = paths.find_input()
            if song is None:
                raise FileNotFoundError("the uploaded file is missing")
            manifest = process(song, paths.root, self.registry, self.cfg,
                               progress=self._progress_writer(job_id), mp3=True,
                               env=self.environment(), fake=self.settings.fake, source_name=job["filename"])
        except JobCancelled:
            clear_outputs(paths)
            self.store.mark_cancelled(job_id)
            log.info("job %s: cancelled", job_id)
        except WorkerStopping:
            clear_outputs(paths)
            self.store.release(job_id)
            log.info("job %s: worker stopping, job put back in the queue", job_id)
        except Exception as err:  # noqa: BLE001 - any failure ends this job, not the worker
            clear_outputs(paths)
            paths.root.mkdir(parents=True, exist_ok=True)
            paths.log.write_text(f"job {job_id} ({job['filename']}) failed\n\n{traceback.format_exc()}")
            self.store.fail(job_id, short_error(err))
            log.warning("job %s: failed: %s (traceback in %s)", job_id, err, paths.log)
        else:
            self.store.finish(job_id, manifest, duration_s=manifest["source"]["duration_s"])
            log.info("job %s: done in %.1f s", job_id, time.monotonic() - started)

    # -- housekeeping ----------------------------------------------------------------------------
    def sweep(self, now: float | None = None) -> list[str]:
        """Delete expired jobs (row + folder) and orphaned folders. Returns the ids removed."""
        now = time.time() if now is None else now
        removed = []
        for job_id in self.store.expired(self.settings.ttl_s, now=now):
            if self.store.delete(job_id) == "deleted":
                shutil.rmtree(self.settings.jobs_dir / job_id, ignore_errors=True)
                removed.append(job_id)
        jobs_dir = self.settings.jobs_dir
        if jobs_dir.is_dir():
            known = self.store.all_ids()
            for d in jobs_dir.iterdir():
                if d.name in known or not d.is_dir() or not valid_job_id(d.name):
                    continue
                if now - d.stat().st_mtime > ORPHAN_AGE_S:
                    shutil.rmtree(d, ignore_errors=True)
                    removed.append(d.name)
        if removed:
            log.info("sweeper removed %d job(s): %s", len(removed), ", ".join(removed))
        return removed

    def maybe_sweep(self) -> None:
        if time.monotonic() - self.last_sweep >= self.settings.sweep_interval_s:
            self.last_sweep = time.monotonic()
            try:
                self.sweep()
            except Exception:  # noqa: BLE001 - never let cleanup kill the worker
                log.exception("sweep failed")

    def recover(self) -> None:
        requeued, failed = self.store.recover_on_startup()
        if requeued or failed:
            log.warning("recovered interrupted jobs: requeued %s, failed %s", requeued, failed)

    def run_forever(self) -> None:
        self.recover()
        log.info("worker ready (fake models: %s, data: %s)", self.settings.fake, self.settings.data_dir)
        while not self.stop_event.is_set():
            self.maybe_sweep()
            if not self.run_once():
                self.stop_event.wait(self.settings.worker_idle_s)
        self.registry.unload_all()
        log.info("worker stopped")

    def install_signal_handlers(self) -> None:
        def handler(signum: int, _frame: Any) -> None:
            log.info("signal %s: stopping after the current progress step", signum)
            self.stop_event.set()

        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.worker", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="config file (default: $GI_CONFIG or config.toml)")
    ap.add_argument("--fake", action="store_true", help="weight-free stand-in models (also GI_FAKE=1)")
    ap.add_argument("--once", action="store_true", help="process at most one queued job, then exit")
    ap.add_argument("--data-dir", type=Path, help="override GI_DATA_DIR")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    cfg = load_config(args.config)
    overrides: dict[str, Any] = {}
    if args.fake:
        overrides["fake"] = True
    if args.data_dir:
        overrides["data_dir"] = args.data_dir.expanduser().resolve()
    worker = Worker(Settings.from_config(cfg, **overrides), cfg)
    if args.once:
        worker.recover()
        worker.run_once()
        return 0
    worker.install_signal_handlers()
    worker.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
