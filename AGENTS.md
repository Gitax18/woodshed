# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, …) working in this repo. Humans should start
with README.md.

## What this is

A web app that isolates the **guitar** from songs, plus a "rest of the mix" backing track, for practice. It has a
Python backend (FastAPI API + a job worker, M1) and a small React frontend with a practice player (M2).
One model: becruily's Mel-Band RoFormer guitar model, on the Mac's GPU (MPS).

**It is guitar only** (`[pipeline] guitar_only = true`, DECISIONS D42). Ukulele, the acoustic/electric split, HQ, vocal
pre-clean and SAM Audio were rejected by the user's ear. Their code (and the Colab notebook, GPU service, spike and
eval) is **parked**: kept and tested, off unless `--profile experimental`. Don't work on it or suggest it unless asked.

## Read before working

1. **docs/STATUS.md**: what's done, what's left, what has *not* been verified yet. Always read it first.
2. **docs/PLAN.md**: the approved end-to-end plan (milestones M0–M4, architecture, API, risks).
3. **docs/DECISIONS.md**: decisions made since the plan, and research findings with sources. It wins over PLAN.md.
4. **MODELS.md**: checkpoints, licenses, hashes, verification status, and the M0 results table.

## Commands

```bash
make setup          # uv sync (torch, msst; mlx-audio on macOS)
make frontend-setup # npm ci in frontend/ (Node 22+)
make dev-fake       # web app with stand-in models: http://127.0.0.1:5173 (Vite) + API :8000 (/api/docs) + worker
make dev            # the same with real models;  make api / make worker run one of them
make check          # ruff + pytest + tsc + Vitest;  make e2e: Playwright full-stack smoke test (fake models)
make test           # pytest (all); `make test-fast` skips @slow (random-weight msst models)
make lint           # ruff
make fetch-models   # download the guitar model to models/ (git-ignored), record SHA-256 (script --all: parked ones too)
make spike-fake     # M0 spike with stand-in models (no weights)
make eval-fake      # M3 chain on synthetic stems + stand-in models -> eval/out/fake/report.md
make eval-prepare SOURCE=moisesdb|mine SRC=<folder> SET=eval/sets/<name>   # = python -m app.evaluation prepare
make eval SET=eval/sets/<name> SYSTEMS=all|local|sam|name,...               # = python -m app.evaluation run
make eval-report OUT="eval/out/a eval/out/b"                                # merged report.md + results.csv
make spike RUNS=local|sam|all [SAM_BACKEND=remote|mlx|torch|none]
uv run python spike/run_models.py --list
make doctor         # = python -m app.cli doctor: GPU, RAM, packages, weights, HF token
make separate SONGS=song.mp3 ARGS="--mp3 --zip"   # = python -m app.cli separate
make colab-notebook # regenerate notebooks/colab.ipynb from scripts/make_colab_notebook.py
make gpu-serve      # SAM HTTP service on a CUDA box;  make modal-deploy  # same on Modal (optional, paid)
```

**The guitar model runs on the Mac** (DECISIONS D43) with `[memory] mps_limit_gb`. Never run the parked models there:
one took the user's RAM to 95 %. Parked commands: `make spike*`, `eval*`, `colab-notebook`, `gpu-serve`, `modal-deploy`.

There's no Docker in dev: Docker on macOS can't use MPS. `PYTORCH_ENABLE_MPS_FALLBACK=1` is
exported by the Makefile.

## Layout

```
config.toml                 model registry ([models.*], kind = msst|sam|ensemble|fake) + [pipeline] defaults
config.experimental.toml    profile that turns the parked features on (guitar_only = false); tests use it
config.colab.toml           profile overlay for Colab's free T4 (deep-merged over config.toml)
backend/app/config.py       load_config(path, profile): overlay merge, ${VAR:-default} expansion, relative paths
backend/app/cli.py          `gi separate` (stems + job.json + zip), `gi doctor`, `gi serve`, `gi worker`
backend/app/settings.py     Settings dataclass: [audio]/[jobs]/[server] + GI_DATA_DIR, GI_FAKE
backend/app/db.py           sqlite3 connection (WAL) + PRAGMA user_version migrations
backend/app/jobs/           store.py (job queue), runner.py (process(): CLI + worker; RESULT_FORMAT v1),
                            importer.py (Colab zip -> done job), layout.py (job folder, allowlists)
backend/app/worker.py       job worker: claim -> runner.process -> finish/fail; cancel; TTL sweeper
backend/app/api/            FastAPI: jobs.py, events.py (SSE), files.py (stems, zips), models.py, common.py
backend/app/audio/peaks.py  <stem>.peaks.json for wavesurfer
backend/app/audio/          probe.py (ffprobe validation), io.py (ffmpeg decode, write_wav), dsp.py, chunking.py
backend/app/separators/     base.py (contract), msst.py, sam_audio.py, sam_backends.py, remote.py,
                            ensemble.py, fake.py, registry.py (Registry(cfg, fake=, sam_backend=, device=))
backend/app/pipeline/run.py PipelineOptions, plan_stages, run_pipeline (the separation tree)
backend/app/profiling.py    PeakMemory (RSS/MPS/CUDA), Timer
backend/gpu_service/        server.py (FastAPI /health, /separate), modal_app.py
backend/tests/              pytest; tests import `app.*` and `gpu_service.*`
spike/run_models.py         M0 spike;  scripts/fetch_models.py  weight downloader
notebooks/colab.ipynb       GENERATED by scripts/make_colab_notebook.py: edit the script, run make colab-notebook
requirements/sam-cuda.txt   pinned SAM Audio install (same commit as gpu_service/modal_app.py; a test checks)
configs/                    vendored MSST YAML configs (MIT, keep attribution headers)
docs/                       PLAN.md, STATUS.md, DECISIONS.md
scripts/dev.py              make dev: API (uvicorn --reload) + worker + Vite (proxies /api)
frontend/src/api.ts         typed API client (mirrors backend/app/api/common.py job_view)
frontend/src/audio/         engine.ts (StemEngine: playback, gains, loop, drift correction), peaks.ts
frontend/src/components/    Player, Transport, StemTrack, Waveform (wavesurfer wrapper), AddSong, Notices
frontend/src/ui/            brand (mark), icons, finishes (song colours), Thumb; look: DESIGN.md
frontend/src/pages/         LibraryPage, AddPage, JobPage, HelpPage;  hooks/useJob.ts (GET + SSE)
frontend/e2e/               Playwright smoke test (playwright.config.ts starts dev.py --fake on :8799)
Dockerfile, compose*.yaml   deployment image, CPU or CUDA (D44); weights are never baked into it
backend/app/evaluation/     M3: sets.py (prepare MoisesDB / your stems -> eval set; load), systems.py (presets run
                            through run_pipeline), metrics.py (SDR, SI-SDR, segment SDR, leakage), hq.py (weight
                            grid, leave-one-out, verdict), runner.py (resumable JSONL), report.py, synthetic.py
eval/testset/README.md      how to record your own stems; eval/testset/*/, eval/sets/, eval/out/ are git-ignored
```

## Invariants: don't break these

- **Separator contract** (`separators/base.py`): input is (2, N) float32 at 44.1 kHz.
  `separate(audio, targets)` returns `{target: (2, N), ..., "other": input − Σ targets}`. `"other"`
  is reserved. Subclasses implement `_separate` (targets only), `_load` and `_unload`. `load()` is
  idempotent and also happens lazily.
- **Partition identity:** the pipeline's stems add back up to the mix exactly (`guitar + ukulele + rest == mix`,
  `electric_guitar + acoustic_guitar == guitar`). Tests check this for every option combination.
- **Guitar only:** `PipelineOptions.validate()` is the one place that refuses parked options. The `cfg` test fixture is
  the experimental profile; `test_guitar_only.py` tests the default config.
- **Memory on the Mac:** `msst.py` slices RoFormer's attention on MPS and caps GPU memory (D43). Don't remove either.
- **Heavy imports are deferred** (torch, msst, sam_audio, mlx). They live inside `load()` or the functions
  that need them, so `app.*` imports cheaply and the GPU image only needs numpy, soxr and fastapi.
- **SAM**: mono 48 kHz internally. The default `output_mode = "mask"` applies SAM's estimate as a soft
  T-F mask to the stereo input (see DECISIONS D6). One SAM pass per target.
- **New models go through config.toml + the registry**, never hard-coded in the pipeline. Document every new
  checkpoint in MODELS.md (source, files, SHA-256, license, status V / V\* / A).
- Model weights (`models/`), job data (`data/`), spike output, test songs and eval data (`eval/sets`, `eval/out`,
  `eval/testset/*/`; MoisesDB is non-commercial) are git-ignored. Never commit them.
- **Colab free-tier rules:** the notebook must not start a web server, tunnel (ngrok, cloudflared, …) or
  remote UI (gradio, …), and must not make the Mac call Colab. A test enforces part of this. Never edit
  `notebooks/colab.ipynb` by hand.
- **`job.json` (`app.jobs.runner.RESULT_FORMAT`, `RESULT_VERSION`) is an interchange format** (Colab → web app
  import, `app/jobs/importer.py`). Adding an optional field is fine; renaming/removing one bumps the version.
- **The API process never imports torch** or loads models: only the worker does (`app/worker.py`). Keep heavy work
  out of `app/api/`. Nothing in a request becomes a filesystem path: ids, stem names and formats go through the
  allowlists in `app/jobs/layout.py`, and zip imports go through the importer's checks.
- One code path writes results: `app.jobs.runner.process()` (CLI, worker, Colab). Don't fork it.
- **Eval systems go through `run_pipeline`** (`app/evaluation/systems.py`), so scores describe what the app
  produces. Only `mix` (baseline) and `split_oracle` (diagnostic) bypass it. The HQ grid's blend must equal
  `EnsembleSeparator` (a test checks). Eval output is append-only JSONL: keep it resumable (D39).
- HQ can be turned off with `[pipeline] hq_model = ""` (the M3 "drop HQ" verdict); `validate()` refuses `hq` then.
- **Player:** `frontend/src/audio/engine.ts` owns playback; wavesurfer only draws (peaks.json + the engine's own
  `<audio>` as `media`, absolute URL so it doesn't reload it). Don't let wavesurfer load or play audio. Gains go
  through the engine (solo/mute rules in `effectiveGain`). Keep `window.__giEngine`: the e2e test reads it.
- `frontend/src/api.ts` types mirror `job_view` / `GET /api/models`: change both sides together.
- Anything heavy in the notebook runs as `!python ...` (a subprocess), never imported into the kernel.

## Conventions

- Python ≥ 3.11 (3.12 recommended), uv for dependencies (`uv add`, keep `uv.lock` committed). Ruff, line length 110.
- Frontend: npm (keep `package-lock.json` committed), TypeScript strict, plain CSS variables in `app.css`, no UI kit.
  Vitest for logic and pages (jsdom; `src/test-setup.ts` stubs media playback), Playwright for the full stack.
- Type hints and `from __future__ import annotations`. Small modules, numpy arrays channels-first.
- API/worker tests use the `settings`, `client` and `worker` fixtures (conftest.py: temp data dir, fake models,
  `worker.run_once()` in-process). Tests use `Registry(cfg, fake=True)` and `FakeSamBackend`, so they need
  no weights or GPU. Tests that need torch/msst are marked `@pytest.mark.slow` and use random weights.
- When you finish or discover a task, update **docs/STATUS.md**. When you change a design decision, add an entry to
  **docs/DECISIONS.md**. When you learn a fact about a model, put it in **MODELS.md**.
- Don't put secrets in files. `HF_TOKEN`, `GPU_SERVICE_TOKEN` and `GPU_SERVICE_URL` come from the environment
  (see `.env.example`).

## Environment notes

- Target machine: MacBook Air M5, 16 GB, no CUDA. msst uses MPS automatically.
- Parked: SAM needs CUDA; `facebook/sam-audio-*` is gated on Hugging Face; Colab's and Kaggle's T4 findings are in MODELS.md.
- The code was first written in a cloud container without a GPU. What has really run since is in STATUS.md.
