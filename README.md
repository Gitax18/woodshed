# guitar-isolator

The app is called **Woodshed**: a library of your songs (`/`), **Add a song** (`/add`), a practice page per song
(`/jobs/<id>`) and Help (`/help`). The look is described in [DESIGN.md](DESIGN.md).

Isolate the **guitar** from a song to practise with, plus a "rest of the mix" backing track. Upload a song in the
web app, wait a few minutes, then practise in the player. It runs on your Mac: nothing is uploaded anywhere.

The model is becruily's open Mel-Band RoFormer guitar model. It needs about 3.3 GB of memory and takes about 1.5x the song's
length on an M5 MacBook Air (measured on a 30-second clip).

- [docs/STATUS.md](docs/STATUS.md): done, left to do, verification state
- [docs/PLAN.md](docs/PLAN.md): the approved end-to-end plan
- [docs/DECISIONS.md](docs/DECISIONS.md): decisions and research findings
- [MODELS.md](MODELS.md): checkpoints, licenses, hashes, M0 results
- [AGENTS.md](AGENTS.md) / [CLAUDE.md](CLAUDE.md): instructions for coding agents

## Setup (macOS on Apple Silicon, or Linux)

Requirements: [uv](https://docs.astral.sh/uv/), ffmpeg (`brew install ffmpeg`), and Python 3.12
(uv installs it).

```bash
make setup            # torch + msst (+ mlx-audio on macOS)
make fetch-models     # the guitar model (45 MB) -> models/, SHA-256 -> models/manifest.json
make test             # unit tests; the "slow" ones build random-weight models through the real msst code
```

From the command line, without the web app:

```bash
python -m app.cli doctor                         # what this machine can run
python -m app.cli separate song.mp3 --mp3 --zip  # stems in results/<song>/
```

## The web app

Needs Node 22+ for the frontend (`brew install node`).

```bash
make setup frontend-setup   # Python deps + frontend deps (npm ci), once
make dev-fake     # http://127.0.0.1:5173 with stand-in models (no downloads or GPU): try the app
make dev          # the same with the real guitar model (make fetch-models first)
make frontend-build         # or: build once, then `make api` + `make worker` serve it on :8000
```

Upload a song, watch the progress, then practise in the player:

- **Guitar: On / Off / Only** (`G` cycles): the full song, play along without the guitar, or the guitar alone.
  Each stem also has a volume slider.
- **Speed** 50–100 % without changing pitch (presets 50/70/85/100 %; `-`/`+` step 5 %).
- **A–B loop:** `A` and `B` (or "Set start" / "Set end") at the playhead, or drag across any waveform. `R` restarts it,
  `L` toggles it, `Esc` clears it and `U` brings
  back the last one. Seeking outside the loop switches it off.
- **Seek** by clicking any waveform; `Space` plays/pauses and `←`/`→` jump 5 s. `Space` still works after a click;
  on a button reached with `Tab` it presses the button.
- **Download** each stem as WAV or MP3, or everything as a zip. Your speed, mix and loop are remembered per song.

The API queues jobs in SQLite (`data/jobs.sqlite3`); the worker process runs the models one job at a
time and writes `data/jobs/<id>/`. Songs are kept until you delete them
(set `[jobs] ttl_hours` to delete them after that many hours instead). No accounts: it binds to 127.0.0.1.

| Endpoint | What it does |
|---|---|
| `POST /api/jobs` | multipart `file` (MP3/WAV/FLAC/M4A, ≤ 100 MB, ≤ 10 min) → 201 job |
| `POST /api/jobs/import` | multipart `file` = a `gi separate --zip` result → 201 job, already done |
| `GET /api/jobs`, `GET /api/jobs/{id}` | job status, progress, and once done: stem URLs and download URLs |
| `GET /api/jobs/{id}/events` | Server-Sent Events: `progress`, then `done` / `error` / `cancelled` |
| `GET /api/jobs/{id}/stems/{stem}.wav` / `.mp3` / `.peaks.json` | stems (Range requests work) and waveform peaks |
| `GET /api/jobs/{id}/download.zip?format=wav\|mp3` | all stems + `job.json` |
| `POST /api/jobs/{id}/cancel`, `DELETE /api/jobs/{id}` | cancel; delete job and files (409 while running) |
| `POST /api/jobs/{id}/retry` | queue a failed or cancelled job again, without re-uploading |
| `GET /api/models` | what this install can do, defaults, limits |

Errors look like `{"detail": {"code": "too_long", "message": "..."}}`. Codes: `too_large` (413),
`unsupported` (415), `too_long` / `no_audio` / `corrupt` / `bad_options` / `sam_unavailable` /
`bad_zip` / `bad_manifest` (422), `job_running` / `not_ready` (409), `not_found` (404).

Example:

```bash
curl -F file=@song.mp3 http://127.0.0.1:8000/api/jobs     # -> {"id": "...", ...}
curl -N http://127.0.0.1:8000/api/jobs/<id>/events                        # live progress
curl -OJ "http://127.0.0.1:8000/api/jobs/<id>/download.zip?format=mp3"
curl -F file=@results/My_Song.zip http://127.0.0.1:8000/api/jobs/import   # a `gi separate --zip` result
```

Tests: `make check` (ruff, pytest, tsc, Vitest) and `make e2e` (Playwright, full stack with stand-in
models; run `cd frontend && npx playwright install chromium` once first).

## Docker (Ubuntu, or Windows with WSL2)

```bash
make docker-up     # build, download the model (45 MB, once), start; http://127.0.0.1:8000
make docker-down   # stop; songs and the model stay in Docker volumes
GI_FAKE=1 docker compose up -d --build   # try it with stand-in models
```

One image (about 2.5 GB on disk) runs as two services, `api` (also serves the frontend) and `worker`. Weights are
in a volume, not in the image. Settings: `GI_PORT` (default 8000), `GI_WORKER_MEMORY` (default `7g`).

- **The containers run the model on the CPU.** On a Mac, use `make dev`: containers can't use the Apple GPU.
- NVIDIA GPU (not tested yet): `docker compose -f compose.yaml -f compose.gpu.yaml up --build -d`.

## Memory

The Mac's GPU shares its RAM, so `config.toml` caps what the app may take: `[memory] mps_limit_gb = 7.0`. If a job needs
more, it fails with "ran out of memory" instead of slowing the Mac.

## Parked experiments

Ukulele, the acoustic/electric split, HQ, vocal pre-clean and SAM Audio were tried and rejected by ear
([DECISIONS.md](docs/DECISIONS.md) D42). The code is still here, off by default: `--profile experimental` turns it on.
So are the tools around it: `notebooks/colab.ipynb`, `backend/gpu_service/`, the M0 spike (`make spike`) and the M3
evaluation (`make eval`, `eval/testset/README.md`). Most need an NVIDIA GPU; don't run them on a 16 GB Mac.

## Layout

```
config.toml              model registry + pipeline defaults
MODELS.md                checkpoints, licenses, hashes, verification status, M0 results
configs/                 vendored MSST model configs (MIT)
backend/app/audio        ffprobe validation, ffmpeg decode, WAV writing, DSP, overlap-add
backend/app/separators   Separator interface, msst / SAM / ensemble / fake implementations, registry
backend/app/pipeline     the separation tree (vocals -> guitar family -> ukulele -> split -> rest)
backend/gpu_service      SAM Audio HTTP service (Modal app + plain FastAPI)
backend/app/cli.py       `gi separate` / `gi doctor` / `gi serve` / `gi worker` (python -m app.cli)
backend/app/api          FastAPI routes (jobs, SSE events, files, models)
backend/app/jobs         job store (SQLite), runner (shared by CLI and worker), importer, folder layout
backend/app/worker.py    job worker + TTL sweeper;  scripts/dev.py runs API + worker + Vite (make dev)
backend/app/evaluation   M3: eval sets (MoisesDB / your stems), systems, metrics, HQ grid, report
eval/                    testset/README.md; eval/sets and eval/out are git-ignored
frontend/                React app: pages/ (upload, job), components/ (player), audio/engine.ts (playback)
config.experimental.toml  profile that turns the parked features on
config.colab.toml        profile for Colab's free T4 (merged over config.toml)
notebooks/colab.ipynb    Colab notebook (generated by scripts/make_colab_notebook.py)
requirements/            sam-cuda.txt: pinned SAM Audio install for CUDA machines
spike/run_models.py      M0 spike
scripts/fetch_models.py  weight downloader with SHA-256 manifest
```
