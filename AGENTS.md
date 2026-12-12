# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, …) working in this repo. Humans should start
with README.md.

## What this is

Woodshed: a web app that splits a song into the **guitar** and the **rest of the mix**, for practice. A Python
backend (FastAPI API + a job worker) and a React frontend with a practice player. One model: becruily's Mel-Band
RoFormer guitar model, on the Mac's GPU (MPS). Ukulele, the acoustic/electric split, HQ, vocal pre-clean and SAM
Audio were rejected by the user's ear and removed (DECISIONS D48); don't bring them back unless asked.

## Read before working

1. **docs/STATUS.md**: what's left and what has *not* been verified yet. Always read it first.
2. **docs/DECISIONS.md**: design decisions and research findings.
3. **MODELS.md**: the model's source, licence, hashes and measurements.

## Commands

```bash
make setup          # uv sync (torch, msst, lv-chordia)
make frontend-setup # npm ci in frontend/ (Node 22+)
make dev-fake       # web app with a stand-in model: http://127.0.0.1:5173 (Vite) + API :8000 (/api/docs) + worker
make dev            # the same with the real model;  make api / make worker run one of them
make check          # ruff + pytest + tsc + Vitest;  make e2e: Playwright full-stack smoke test (stand-in model)
make test           # pytest (all); `make test-fast` skips @slow (random-weight msst models)
make fetch-models   # download the guitar model to models/ (git-ignored), record SHA-256
make doctor         # = python -m app.cli doctor: GPU, RAM, packages, weights
make separate SONGS=song.mp3 ARGS="--mp3 --zip"   # = python -m app.cli separate
```

There's no Docker in dev: Docker on macOS can't use MPS. `PYTORCH_ENABLE_MPS_FALLBACK=1` is exported by the Makefile.

## Layout

```
config.toml                 model registry ([models.*], kind = msst|fake) + app settings
backend/app/config.py       load_config(path): config.toml, paths relative to it
backend/app/cli.py          `gi separate` (stems + job.json + zip), `gi doctor`, `gi serve`, `gi worker`
backend/app/settings.py     Settings dataclass: [audio]/[jobs]/[server] + GI_DATA_DIR, GI_FAKE
backend/app/db.py           sqlite3 connection (WAL) + PRAGMA user_version migrations
backend/app/jobs/           store.py (job queue), runner.py (process(): CLI + worker), layout.py (job folder, allowlists)
backend/app/chords/         chords of the guitar stem (optional lv-chordia; recognizer.py imports torch: worker only)
backend/app/worker.py       job worker: claim -> runner.process -> finish/fail; cancel; TTL sweeper
backend/app/api/            FastAPI: jobs.py, events.py (SSE), files.py (stems, zips), models.py, common.py
backend/app/audio/          probe.py (ffprobe validation), io.py (ffmpeg decode, write_wav), dsp.py, peaks.py
backend/app/separators/     base.py (contract), msst.py, fake.py, registry.py (Registry(cfg, fake=, device=))
backend/app/pipeline.py     run_pipeline: mix -> guitar + rest
backend/app/profiling.py    PeakMemory (RSS/MPS/CUDA), Timer
backend/tests/              pytest; tests import `app.*`
scripts/dev.py              make dev: API (uvicorn --reload) + worker + Vite (proxies /api)
frontend/src/api.ts         typed API client (mirrors backend/app/api/common.py job_view)
frontend/src/audio/         engine.ts (StemEngine: playback, gains, loop, drift correction), peaks.ts
frontend/src/components/    Player, Transport, StemTrack, Waveform (wavesurfer wrapper), AddSong, Notices
frontend/src/ui/            brand (mark), icons, finishes (song colours), Thumb; look: DESIGN.md
frontend/src/pages/         LibraryPage, AddPage, JobPage, HelpPage;  hooks/useJob.ts (GET + SSE)
frontend/e2e/               Playwright smoke test (playwright.config.ts starts dev.py --fake on :8799)
Dockerfile, compose*.yaml   deployment image, CPU or CUDA (D44); weights are never baked into it
```

## Invariants: don't break these

- **Separator contract** (`separators/base.py`): input is (2, N) float32 at 44.1 kHz.
  `separate(audio, targets)` returns `{target: (2, N), ..., "other": input − Σ targets}`. `"other"`
  is reserved. Subclasses implement `_separate` (targets only), `_load` and `_unload`. `load()` is
  idempotent and also happens lazily.
- **Partition identity:** `guitar + rest == mix` exactly. Tests check it.
- **Memory on the Mac:** `msst.py` slices RoFormer's attention on MPS and caps GPU memory (D43). Don't remove either.
- **Heavy imports are deferred** (torch, msst). They live inside `load()` or the functions that need them, so
  `app.*` imports cheaply.
- **New models go through config.toml + the registry**, never hard-coded in the pipeline. Document every new
  checkpoint in MODELS.md (source, files, SHA-256, licence, status).
- Model weights (`models/`), job data (`data/`), separation output (`results/`) and test songs (`songs_in/`) are
  git-ignored. Never commit them.
- **Chords never touch the job:** asked for after it is done (`chords_status`), saved as `chords.json`. Never show
  more certainty than `app/chords/segments.py` gives.
- **The API process never imports torch** or loads models: only the worker does (`app/worker.py`). Keep heavy work
  out of `app/api/`. Nothing in a request becomes a filesystem path: ids, stem names and formats go through the
  allowlists in `app/jobs/layout.py`.
- One code path writes results: `app.jobs.runner.process()` (CLI and worker). Don't fork it.
- **Player:** `frontend/src/audio/engine.ts` owns playback; wavesurfer only draws (peaks.json + the engine's own
  `<audio>` as `media`, absolute URL so it doesn't reload it). Don't let wavesurfer load or play audio. Gains go
  through the engine (solo/mute rules in `effectiveGain`). Keep `window.__giEngine`: the e2e test reads it.
- `frontend/src/api.ts` types mirror `job_view` / `GET /api/models`: change both sides together.

## Conventions

- Python ≥ 3.11 (3.12 recommended), uv for dependencies (`uv add`, keep `uv.lock` committed). Ruff, line length 110.
- Frontend: npm (keep `package-lock.json` committed), TypeScript strict, plain CSS variables in `app.css`, no UI kit.
  Vitest for logic and pages (jsdom; `src/test-setup.ts` stubs media playback), Playwright for the full stack.
- Type hints and `from __future__ import annotations`. Small modules, numpy arrays channels-first.
- API/worker tests use the `settings`, `client` and `worker` fixtures (conftest.py: temp data dir, stand-in model,
  `worker.run_once()` in-process). Tests use `Registry(cfg, fake=True)`, so they need no weights or GPU. Tests that
  need torch/msst are marked `@pytest.mark.slow` and use random weights (`tests/data/roformer.yaml`).
- When you finish or discover a task, update **docs/STATUS.md**. When you change a design decision, add an entry to
  **docs/DECISIONS.md**. When you learn a fact about a model, put it in **MODELS.md**.
- Don't put secrets in files.

## Environment notes

- Target machine: MacBook Air M5, 16 GB, no CUDA. msst uses MPS automatically.
