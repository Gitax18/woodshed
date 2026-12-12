# Development

How to run, test and find your way around the code. For installing and using Woodshed, see the
[README](../README.md). Agent instructions are in [AGENTS.md](../AGENTS.md).

## Commands

```bash
make setup frontend-setup   # once
make dev-fake               # stand-in models: no downloads or GPU
make test                   # pytest; `make test-fast` skips the slow random-weight model tests
make check                  # ruff + pytest + tsc + Vitest
make e2e                    # Playwright, full stack; first: cd frontend && npx playwright install chromium
```

Command line, without the web app:

```bash
uv run python -m app.cli doctor
uv run python -m app.cli separate song.mp3 --mp3 --zip   # stems in results/<song>/
```

## API

The API queues jobs in SQLite (`data/jobs.sqlite3`); the worker process runs the models one job at a
time and writes `data/jobs/<id>/`. Songs are kept until you delete them
(set `[jobs] ttl_hours` to delete them after that many hours instead). No accounts: it binds to 127.0.0.1.

| Endpoint | What it does |
|---|---|
| `POST /api/jobs` | multipart `file` (MP3/WAV/FLAC/M4A, ≤ 100 MB, ≤ 10 min) → 201 job |
| `GET /api/jobs`, `GET /api/jobs/{id}` | job status, progress, and once done: stem URLs and download URLs |
| `GET /api/jobs/{id}/events` | Server-Sent Events: `progress`, then `done` / `error` / `cancelled` |
| `GET /api/jobs/{id}/stems/{stem}.wav` / `.mp3` / `.peaks.json` | stems (Range requests work) and waveform peaks |
| `GET /api/jobs/{id}/download.zip?format=wav\|mp3` | all stems + `job.json` |
| `POST /api/jobs/{id}/cancel`, `DELETE /api/jobs/{id}` | cancel; delete job and files (409 while running) |
| `POST /api/jobs/{id}/retry` | queue a failed or cancelled job again, without re-uploading |
| `GET` / `POST /api/jobs/{id}/chords` | read the chords of a done job / ask for them (`status`: none, queued, running, done, error) |
| `GET /api/models` | whether the model is installed, and the upload limits |

Errors look like `{"detail": {"code": "too_long", "message": "..."}}`. Codes: `too_large` (413),
`unsupported` (415), `too_long` / `no_audio` / `corrupt` (422), `job_running` / `not_ready` / `not_installed` (409), `not_found` (404).

Example:

```bash
curl -F file=@song.mp3 http://127.0.0.1:8000/api/jobs     # -> {"id": "...", ...}
curl -N http://127.0.0.1:8000/api/jobs/<id>/events                        # live progress
curl -OJ "http://127.0.0.1:8000/api/jobs/<id>/download.zip?format=mp3"
```

## Layout

```
config.toml              model registry + app settings
MODELS.md                the model: source, licence, hashes, measurements
backend/app/audio        ffprobe validation, ffmpeg decode, WAV/MP3 writing, DSP, waveform peaks
backend/app/separators   Separator interface, the msst model and its stand-in, registry
backend/app/pipeline.py  mix -> guitar + rest
backend/app/chords       chords of the guitar stem: model (worker only), confidence levels, stand-in
backend/app/cli.py       `gi separate` / `gi doctor` / `gi serve` / `gi worker` (python -m app.cli)
backend/app/api          FastAPI routes (jobs, SSE events, files, models)
backend/app/jobs         job store (SQLite), runner (shared by CLI and worker), folder layout
backend/app/worker.py    job worker + TTL sweeper;  scripts/dev.py runs API + worker + Vite (make dev)
frontend/                React app: pages/ (library, add, song, help), components/ (player), audio/engine.ts
scripts/fetch_models.py  weight downloader with SHA-256 manifest
docs/index.html          landing page, self-contained; deployed to Vercel (vercel.json)
```

## Deploying the landing page to Vercel

Only the static landing page is deployed. The app itself needs a long-running worker, the models and several GB
of memory, so it runs on your own computer.

1. On https://vercel.com/new, import `Gitax18/woodshed`.
2. Keep the defaults (root directory = the repository root) and deploy. `vercel.json` copies `docs/index.html` and
   `docs/assets/` into `public/`; nothing is installed or compiled.
3. Every push to `main` then deploys again.

Or from a terminal: `npx vercel` (preview), `npx vercel --prod`. `.vercelignore` limits the upload to the page.
