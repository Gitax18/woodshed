# guitar-isolator

Isolate guitar and ukulele stems from songs to practise with, plus a "rest of the mix" backing
track. The models are open: becruily's Mel-Band RoFormer guitar model, Demucs htdemucs_6s, and Meta
SAM Audio for ukulele and the acoustic/electric split. All of them sit behind one `Separator`
interface (`backend/app/separators`), so they can be swapped, compared or combined from `config.toml`.

**Status: M1 (API + worker), M2 (web app + practice player) and the M3 evaluation tooling are built;
M3's real numbers need real model runs.** Tests pass with stand-in models; no real model has run yet. The models run on **Google Colab's free
GPU** (see below) or on the Mac, and Colab results can be imported into the web app.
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
make fetch-models     # becruily guitar, htdemucs_6s, Kim vocal RoFormer -> models/, SHA-256 -> models/manifest.json
make test             # unit tests; the "slow" ones build random-weight models through the real msst code
```

For SAM Audio (ukulele and the acoustic/electric split), first request access to
`facebook/sam-audio-base` on Hugging Face and run `hf auth login`. Then pick a backend:

| `SAM_BACKEND` | Where SAM runs | Notes |
|---|---|---|
| `remote` (default) | rented GPU via `backend/gpu_service` (Modal or any CUDA box) | set `GPU_SERVICE_URL` and `GPU_SERVICE_TOKEN`; see [backend/gpu_service/README.md](backend/gpu_service/README.md) |
| `mlx` | on the Mac through mlx-audio (experimental) | M0 checks whether it is usable on 16 GB |
| `torch` | official code, on a CUDA machine | Colab (`--profile colab` sets this), or the spike on a GPU box |
| `none` | disabled | ukulele and split runs are skipped |

## Run it on Google Colab (free GPU)

`notebooks/colab.ipynb` runs everything on Colab's free T4: the guitar RoFormer, Demucs, the vocal
model and SAM Audio (ukulele, acoustic/electric split). Nothing runs on your Mac.

1. Get the code to Colab: push this repo to GitHub (private works: add a `GH_TOKEN` Colab secret), or
   run `git bundle create guitar-isolator.bundle --all` and upload the file to Google Drive under
   `guitar-isolator/`.
2. Open the notebook in Colab: *File → Upload notebook* (or, once on GitHub,
   `https://colab.research.google.com/github/<you>/guitar-isolator/blob/main/notebooks/colab.ipynb`).
3. *Runtime → Change runtime type → T4 GPU*. For SAM, request access to `facebook/sam-audio-base` on
   Hugging Face and add your token as the Colab secret `HF_TOKEN`.
4. Run the cells in order. Results (24-bit WAV + MP3 per stem, `job.json`, a zip per song) download
   to your computer and stay on Drive under `guitar-isolator/results/`. Import a zip into the web app
   on the web app's start page ("Import a Colab result").

The notebook follows Colab's free-tier rules: it starts no web server, tunnel or remote UI
(DECISIONS D15). SAM base on a 15 GB T4 is unverified: the notebook's last cell lists what to try if it
runs out of memory. The same command works anywhere:

```bash
python -m app.cli doctor                                   # what this machine can run
python -m app.cli separate song.mp3 --ukulele --split --mp3 --zip
python -m app.cli separate --profile colab songs/*         # Colab settings (config.colab.toml)
```

## The web app

Needs Node 22+ for the frontend (`brew install node`).

```bash
make setup frontend-setup   # Python deps + frontend deps (npm ci), once
make dev-fake     # http://127.0.0.1:5173 with stand-in models (no downloads or GPU): try the app
make dev          # the same with the real models (make fetch-models first)
make frontend-build         # or: build once, then `make api` + `make worker` serve it on :8000
```

Upload a song (or import a Colab result zip), watch the progress, then practise in the player:

- **Solo (S) / mute (M) / volume** per stem; the "rest of the mix" is your backing track.
- **Speed** 50–100 % without changing pitch (presets 50/70/85/100 %).
- **A–B loop:** drag across the top waveform; drag or resize the shaded region; `L` toggles it and `Esc` clears it.
- **Seek** by clicking any waveform; `Space` plays/pauses and `←`/`→` jump 5 s.
- **Download** each stem as WAV or MP3, or everything as a zip. Your speed, mix and loop are remembered per song.

The API queues jobs in SQLite (`data/jobs.sqlite3`); the worker process runs the models one job at a
time and writes `data/jobs/<id>/`. Jobs and their files are deleted 24 h after they finish
(`[jobs] ttl_hours`). No accounts: it binds to 127.0.0.1.

| Endpoint | What it does |
|---|---|
| `POST /api/jobs` | multipart `file` (MP3/WAV/FLAC/M4A, ≤ 100 MB, ≤ 10 min) + `guitar` `ukulele` `split` `hq` `preclean` (true/false; omitted = config default) → 201 job |
| `POST /api/jobs/import` | multipart `file` = a `gi separate --zip` result (e.g. from Colab) → 201 job, already done |
| `GET /api/jobs`, `GET /api/jobs/{id}` | job status, progress, and once done: stem URLs and download URLs |
| `GET /api/jobs/{id}/events` | Server-Sent Events: `progress`, then `done` / `error` / `cancelled` |
| `GET /api/jobs/{id}/stems/{stem}.wav` / `.mp3` / `.peaks.json` | stems (Range requests work) and waveform peaks |
| `GET /api/jobs/{id}/download.zip?format=wav\|mp3` | all stems + `job.json` |
| `POST /api/jobs/{id}/cancel`, `DELETE /api/jobs/{id}` | cancel; delete job and files (409 while running) |
| `GET /api/models` | which options work here (SAM status and why not), defaults, limits |

Errors look like `{"detail": {"code": "too_long", "message": "..."}}`. Codes: `too_large` (413),
`unsupported` (415), `too_long` / `no_audio` / `corrupt` / `bad_options` / `sam_unavailable` /
`bad_zip` / `bad_manifest` (422), `job_running` / `not_ready` (409), `not_found` (404).

Example:

```bash
curl -F file=@song.mp3 -F ukulele=true http://127.0.0.1:8000/api/jobs     # -> {"id": "...", ...}
curl -N http://127.0.0.1:8000/api/jobs/<id>/events                        # live progress
curl -OJ "http://127.0.0.1:8000/api/jobs/<id>/download.zip?format=mp3"
curl -F file=@results/My_Song.zip http://127.0.0.1:8000/api/jobs/import   # a Colab result
```

Tests: `make check` (ruff, pytest, tsc, Vitest) and `make e2e` (Playwright, full stack with stand-in
models; run `cd frontend && npx playwright install chromium` once first).

## Evaluating the models (M3)

Measures how close each setting gets to the true stems, so the defaults in `config.toml` come from
numbers. It compares RoFormer and Demucs, the HQ blend of the two, vocal pre-clean, the acoustic/electric
split (prompted for electric or for acoustic), and where to look for ukulele.

1. **Get reference stems.** Use one or both:
   - [MoisesDB](https://music.ai/research/) (multitracks with guitar labelled acoustic/electric;
     CC BY-NC-SA, non-commercial).
   - Songs you record as separate parts: `eval/testset/README.md` explains how. This is the only source
     of ukulele ground truth.
2. **Make an eval set** (small FLAC folders, 44.1 kHz, `track.json` per song):
   ```bash
   uv run python -m app.evaluation prepare moisesdb ~/moisesdb --list          # candidate songs
   make eval-prepare SOURCE=moisesdb SRC=~/moisesdb SET=eval/sets/moisesdb10 ARGS="--limit 10 --excerpt 60"
   make eval-prepare SOURCE=mine SRC=eval/testset SET=eval/sets/mine
   ```
3. **Run it.**
   - On the Mac: `make eval SET=eval/sets/moisesdb10 SYSTEMS=local` (RoFormer, Demucs, pre-clean and the
     HQ grid).
   - On Colab (SAM): upload the set folder to Drive and run step 12 of the notebook.
   - Runs are resumable: run the same command again after an interruption.
4. **Read `eval/out/<set>/report.md`.** It starts with recommendations, followed by per-target tables
   (SDR / SI-SDR / segment SDR / improvement over the raw mix / leakage), the HQ verdict with the
   `config.toml` lines to apply, run time and memory, and per-song scores. To combine runs from several
   machines into one report: `make eval-report OUT="eval/out/a eval/out/b" ARGS="--dest eval/out/all"`.

`make eval-fake` runs the whole chain on synthetic stems with stand-in models (a plumbing check: the
numbers mean nothing). Systems: `uv run python -m app.evaluation run --help`.

## M0: the spike

Put 3 test songs in `spike/songs/`: (1) a band mix with electric and acoustic guitar, (2) an
acoustic singer-songwriter track, (3) a ukulele-led song.

```bash
make spike-fake                                  # plumbing check with stand-in models (no weights)
make spike RUNS=local                            # RoFormer, Demucs, vocal pre-clean, HQ ensemble
make spike RUNS=sam SAM_BACKEND=mlx              # SAM on the Mac (experimental)
make spike RUNS=sam                              # SAM via the GPU service
uv run python spike/run_models.py --list         # every run and what it answers
```

Results go to `spike/out/<song>/<run>/*.wav` (listen to them), `result.json` per run, and
`spike/out/summary.md` (RTF, peak RSS/MPS/CUDA memory, notes). Copy the answers into the
"M0 results" table in MODELS.md.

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
config.colab.toml        profile for Colab's free T4 (merged over config.toml)
notebooks/colab.ipynb    Colab notebook (generated by scripts/make_colab_notebook.py)
requirements/            sam-cuda.txt: pinned SAM Audio install for CUDA machines
spike/run_models.py      M0 spike
scripts/fetch_models.py  weight downloader with SHA-256 manifest
```
