# Project status

Last updated: 2026-12-11. Update this file whenever a task is finished or a new one is found.

**The project is guitar only (D42), and it runs on the Mac (D43).** Upload a song, get two stems: the guitar and
the rest of the mix. One model: becruily's guitar RoFormer, which the user picked by ear on 2026-12-11. The web
app (M1, M2) is built and tested. **Next: the user tries a full song in `make dev`.**

Parked (code kept, off by default, `--profile experimental` turns it on): ukulele, the acoustic/electric split, HQ,
vocal pre-clean, SAM Audio, Colab, Kaggle, the GPU service. The user rejected these by ear and called them a waste
of time: don't work on them unless asked.

Plan: [PLAN.md](PLAN.md) · Decisions and research findings: [DECISIONS.md](DECISIONS.md) ·
Models: [../MODELS.md](../MODELS.md)

---

## Verification state (read this first)

The code was written in a cloud container (Linux x86_64, Python 3.12, no GPU) whose network blocks
huggingface.co, the Demucs weight host and Colab. It was set up on the Mac (M5, macOS 26.6) on 2026-12-11. So far:

| Check | State |
|---|---|
| `uv sync --extra models --extra dev` (torch 2.11.0, torchaudio 2.11.0, msst 0.1.0) | ✅ Linux; `uv.lock` is universal and includes the macOS-only mlx-audio |
| `make test`: 117 tests, including the 4 `slow` ones that build random-weight RoFormer/htdemucs through real msst | ✅ pass on Linux/CPU (2026-12-09) |
| `make lint` (ruff, rule set pinned in pyproject) | ✅ pass |
| `python -m app.cli separate --fake ...` and `gi doctor --profile colab` | ✅ run by hand; stems, MP3s, job.json and zip written |
| `make dev-fake` + curl: upload → SSE progress → done → stem with Range (206) → zip → import a `gi separate --fake --zip` result → delete; clean shutdown on SIGINT/SIGTERM | ✅ run by hand (2026-12-09) |
| `make frontend-test` (tsc + 21 Vitest tests) and `make e2e` (Playwright, Chromium, full stack with stand-in models: upload → progress → 5 stems → play → solo → 70 % with pitch preserved → drift < 60 ms over 8 s → A–B loop → downloads → reload → import) | ✅ pass on Linux (2026-12-09); measured drift in headless Chromium: max 0.16 ms, no corrections needed |
| `make dev-fake` with Vite (proxy + SSE), screenshots in light and dark mode | ✅ checked (2026-12-09) |
| M3 tooling: `make eval-fake` (synthetic MoisesDB-shaped + your-recordings-shaped sources → prepare → run all systems with stand-in models → merged report), kill mid-run + resume (no duplicate rows, HQ grid recomputed) | ✅ run by hand (2026-12-09) |
| MoisesDB loader on the **real** `data.json` files (strings taken from the moisesdb library's code, D35) | ❌ not possible here (no dataset): check with `prepare moisesdb --list` |
| The player **by ear** (real audio output, 3 min at 70 %, loop wrap clicks, pitch at 50 %), and in Safari | ❌ not possible here: do it on the Mac (see M2 follow-ups) |
| `notebooks/colab.ipynb` | ⚠️ generated and syntax-checked; **never run on Colab** |
| `make setup frontend-setup`, `make check`, `make e2e` on the Mac | ✅ pass (2026-12-11): ruff, 143 pytest, 22 Vitest, 1 Playwright, after fixing two tests. A 144th test (RoFormer on MPS) was added later and passes on its own; the full suite has not been re-run with it |
| `torch.backends.mps.is_available()` on the Mac | ✅ True (torch 2.11.0) |
| `make dev-fake` on the Mac | ✅ starts; the page and `/api/health` answer (2026-12-11). Not yet tried by ear or in Safari |
| `make fetch-models` (real downloads, hashes) | ✅ all 4 files on the Mac (2026-12-11); hashes in MODELS.md |
| Real model inference (RoFormer, Demucs, SAM) | ⚠️ guitar RoFormer ran once on the Mac's GPU, on a 20 s synthetic clip. The vocal pre-clean run was killed (RAM), so real runs move off the Mac (D41). ✅ On a Kaggle T4 (2026-12-11): guitar RoFormer, vocal pre-clean and HQ with Demucs ran on 30 s of a real song (numbers in MODELS.md); the user prefers guitar-only over pre-clean, but says quality isn't good enough yet. SAM Base ran the ukulele + split pipeline on the same clip |
| SAM Audio on a T4 (install, bf16, memory) | ⚠️ installs, loads and runs on a Kaggle T4 with random weights (2026-12-11; numbers in MODELS.md). Real Base and Large weights also ran (2026-12-11). Jobs started through the API can't read Kaggle secrets, so the weights are mounted from a private notebook's output |
| **Guitar model on the Mac, memory-limited** (30 s of a real song, 4 GB GPU cap) | ✅ 2026-12-11: 44.7 s (RTF 1.49), peak footprint 3.3 GB, at least 58 % of RAM free throughout. Same stem as on Kaggle (difference 60 dB below the stem) |
| Guitar-only app: ruff, 156 pytest, tsc, 23 Vitest, 1 Playwright on the Mac | ✅ pass (2026-12-11) |
| A **full song** on the Mac with the real model, through the web app | ❌ not run yet |
| `modal deploy` of the GPU service | ❌ never run (now optional, see D15) |

Fixed on the Mac (2026-12-11): the guitar model's stem name in `config.toml` (`Guitar`; it could not load on any machine); RoFormer
on Apple GPUs (D40); a test that needed ffmpeg's libvorbis (Homebrew has none); a test that relied on directory order; SAM's loader with huggingface_hub >= 1.0 (`sam_backends.py`).

Fixed while getting the tests to pass: torchaudio 2.11.1 doesn't load with torch 2.11.0 (now capped
`<2.11.1`); script-loading tests needed `sys.modules` registration on Python 3.13; one ensemble test
asserted after re-loading the models it checked.

---

## Done

### M0: CLI spike (code complete, tests pass; no real model has run yet)
- [x] Repo scaffold: `pyproject.toml` (uv, hatchling; extras `models`, `mlx`, `dev`), `uv.lock`, `.python-version` (3.12), `Makefile`, `.gitignore`, `config.toml`.
- [x] Vendored MSST configs (MIT, with attribution headers): `configs/config_htdemucs_6stems.yaml`, `configs/config_vocals_mel_band_roformer_kj.yaml`.
- [x] `backend/app/config.py`: loads `config.toml`, expands `${VAR:-default}`, resolves paths relative to the config file.
- [x] `backend/app/audio/`
  - `probe.py`: ffprobe validation (format/codec allowlist, duration, size) raising `AudioValidationError(code)`.
  - `io.py`: ffmpeg decode to (2, N) float32 at 44.1 kHz; `write_wav`.
  - `dsp.py`: soxr resampling, numpy STFT/iSTFT, `soft_mask_extract`, `band_extract`.
  - `chunking.py`: overlap-add with sin²/cos² crossfades; exact for an identity function.
- [x] `backend/app/separators/`
  - `base.py`: the `Separator` contract (see AGENTS.md).
  - `msst.py`: `MsstSeparator` wraps `msst.Separator` (RoFormer and htdemucs).
  - `sam_backends.py`: `TorchSamBackend` (official code, CUDA) and `MlxSamBackend` (mlx-audio).
  - `remote.py`: `RemoteSamBackend` and the npz wire format.
  - `sam_audio.py`: `SamAudioSeparator`, with chunking, the 48 kHz mono round-trip, and `mask`/`raw` output modes.
  - `ensemble.py`: HQ weighted average.
  - `fake.py`: band-pass stand-ins plus `FakeSamBackend`.
  - `registry.py`: builds everything from config; `fake=True` swaps in the stand-ins.
- [x] `backend/app/pipeline/run.py`: the separation tree (pre-clean → guitar family → ukulele → electric/acoustic → rest). Stages are weighted for progress, timings are recorded per stage, and models are unloaded between stages.
- [x] `backend/app/profiling.py`: `PeakMemory` (RSS, MPS driver memory, CUDA peak) and `Timer`.
- [x] `backend/gpu_service/`: `server.py` (FastAPI `/health` and `/separate`, bearer token, input limits, GPU lock), `modal_app.py` (L4, scales to zero, HF cache volume; **never deployed**), `README.md`.
- [x] `scripts/fetch_models.py`: hf:// and https downloads; SHA-256 recorded in `models/manifest.json`; lists the repo's files when a filename is wrong.
- [x] `spike/run_models.py`: 16 runs with the defaults. Guitar models; SAM per prompt × mask/raw; SAM window sweep; reranking; span prediction; `ukulele_absorption`; `pipeline_full`. Writes per-run `result.json` and `summary.{json,md}`. Supports `--fake`, `--list`, `--runs local|sam|names`.
- [x] Tests (`backend/tests/`, 6 files): DSP and chunking, audio I/O for each format, separators and pipeline partition identity for 9 option sets, GPU service and remote client, msst with random weights (marked `slow`), spike in fake mode.
- [x] Docs: README.md, MODELS.md (verification status, with TODO cells for M0 results), docs/PLAN.md, docs/STATUS.md, docs/DECISIONS.md, AGENTS.md, CLAUDE.md, `.env.example`.

### Google Colab free tier support (2026-12-09; tests pass, notebook never run on Colab)
- [x] Config profiles: `config.<name>.toml` deep-merged over `config.toml` (`load_config(profile=)`, `$GI_PROFILE`, `--profile`). `config.colab.toml`: SAM via torch on the T4, bf16, 10 s windows, no span prediction or reranking.
- [x] SAM memory controls (`sam_backends.py`, `sam_audio.py`, `config.toml`): `dtype` (float32 | bfloat16 | float16 | auto), `drop_modules`, `load_kwargs`, `SAM_MODEL_ID`; on a GPU out-of-memory error the window is halved and retried down to `min_chunk_s`.
- [x] `backend/app/cli.py` (`python -m app.cli` or `gi`): `separate` (songs → 24-bit WAV + optional MP3 + `job.json` + zip, partition check, keeps going after a failed song) and `doctor` (GPU, RAM, packages, weights, HF token, warnings; `--sam` loads SAM once and lists its submodule sizes).
- [x] `notebooks/colab.ipynb`, generated by `scripts/make_colab_notebook.py` (`make colab-notebook`; a test fails if they differ): settings → GPU check → Drive + code (GitHub or a git bundle on Drive) → install → token/profile/caches → weights → doctor → songs → separate → download → M0 spike → troubleshooting.
- [x] `requirements/sam-cuda.txt` pins SAM Audio (same commit as `modal_app.py`; a test checks).
- [x] `make doctor`, `make separate SONGS=... ARGS=...`, `make colab-notebook`. `results/` and `songs_in/` are git-ignored.
- [x] Tests: `backend/tests/test_colab.py` (profiles, dtype, drop_modules, OOM fallback, CLI end to end, notebook in sync, pins).

### M1: backend API + job worker (2026-12-09; code complete, 39 new tests pass, stand-in models only)
- [x] `app/settings.py` (frozen dataclass: `[audio]`, `[jobs]`, `[server]` + `GI_DATA_DIR`, `GI_FAKE`) and `app/db.py` (stdlib sqlite3, WAL, `busy_timeout`, `PRAGMA user_version` migrations). No SQLModel or pydantic-settings (D22).
- [x] `app/jobs/store.py`: one `jobs` table; atomic `claim_next` (`UPDATE … RETURNING`), progress with cancel flag, finish/fail/cancel/release, delete (refused while running), TTL query, crash recovery (requeue once, then error).
- [x] `app/jobs/layout.py` (flat job folder, allowlisted ids/stems/formats), `app/jobs/runner.py` (`process()`: the one code path for `gi separate`, the worker and Colab; D23), `app/audio/peaks.py` (`<stem>.peaks.json` for wavesurfer).
- [x] `app/jobs/importer.py`: Colab result zip → done job. Safe extraction (no traversal, absolute paths, symlinks; 2 GB / 64 files; Finder junk ignored), format/version check, MP3s and peaks generated if missing.
- [x] `app/worker.py` (`python -m app.worker`, `gi worker`, `make worker`): one job at a time; progress ≤ 2 writes/s; cooperative cancel (D26); short error in the row + traceback in `worker.log`; sweeper for expired jobs and orphan folders; SIGINT/SIGTERM puts the running job back in the queue.
- [x] `app/api/` (`gi serve`, `make api`): `POST /api/jobs`, `POST /api/jobs/import`, `GET /api/jobs[/{id}]`, `POST …/cancel`, `DELETE`, `GET …/events` (SSE), `GET …/stems/<stem>.wav|.mp3|.peaks.json` (Range), `GET …/download.zip?format=wav|mp3` (cached, D24), `GET /api/models` (SAM status, D27), `/api/health`, `/api/docs`. Errors are `{"detail": {"code", "message"}}`. Serves `frontend/dist` when it exists.
- [x] `scripts/dev.py` (`make dev`, `make dev-fake`): API with auto-reload + worker; Ctrl+C stops both.
- [x] Tests: `test_store.py`, `test_worker.py`, `test_api.py` (incl. SSE, Range, zips, all rejection codes, `sam_unavailable`), `test_importer.py`, `test_peaks.py`. The CLI now calls `runner.process` and its tests are unchanged.

### M2: React frontend + practice player (2026-12-09; code complete, tests pass, stand-in models only)
- [x] `frontend/` (Vite 8, React 19, TypeScript 7, react-router, wavesurfer.js 8; no UI kit; D28). `make frontend-setup` (npm ci), `make frontend-build`, `make frontend-test`, `make e2e`, `make check`.
- [x] Upload page: drop zone, stem options from `GET /api/models` (ukulele/split disabled with the reason when SAM is unavailable), upload progress, error messages by code, "Import a Colab result" (zip), recent songs with status and delete.
- [x] Job page: live progress over SSE (stage names, %, cancel, "cancelling…"), error/cancelled states, delete.
- [x] Player (`src/audio/engine.ts`, D29–D31): one `<audio>` per stem (MP3) with `preservesPitch`, Web Audio gains, master-clock drift correction (rate nudge 15–60 ms, seek above), solo/mute/volume, speed 50–100 % with presets, A–B loop dragged on the overview waveform (Regions plugin), keyboard shortcuts (Space, ←/→, L, Esc), per-stem WAV/MP3 and zip downloads; settings saved per job in localStorage. wavesurfer only draws (peaks.json), it never plays.
- [x] Backend: SPA fallback so `/jobs/<id>` survives a reload (D32). `scripts/dev.py` starts Vite too (D33).
- [x] Tests: `src/audio/engine.test.ts` (gains, loop, drift nudge/seek, destroy), `peaks.test.ts`, `api.test.ts`, `pages/pages.test.tsx` (SAM-unavailable UI, SSE progress → player, failed and missing jobs); `e2e/smoke.spec.ts`.

### M3: evaluation tooling (2026-12-09; code complete, tests pass, stand-in models only)
- [x] `backend/app/evaluation/` (`python -m app.evaluation prepare|run|report|synth`, D34):
  - `sets.py`: MoisesDB and your-recordings sources → canonical eval sets with present/absent/unknown references (D35).
  - `systems.py`: 9 systems, all through `run_pipeline` except `mix` and `split_oracle` (D36).
  - `metrics.py`: SDR, SI-SDR, segment SDR, leakage (D37).
  - `hq.py`: weight grid, leave-one-out, keep/drop verdict (D38).
  - `runner.py`: resumable JSONL, timing, peak memory, env (D39).
  - `report.py`: `report.md` with recommendations and `config.toml` lines, plus `results.csv`; merges folders.
  - `synthetic.py`: test sources.
- [x] HQ can be switched off with `[pipeline] hq_model = ""`: `validate()` refuses `hq`, `GET /api/models` marks it unavailable, and the upload page greys it out with the reason.
- [x] Colab notebook step 12 "Evaluate" (resumable into Drive `eval-out/`). `make eval-prepare`, `eval`, `eval-report`, `eval-fake`. `eval/testset/README.md`.
- [x] Tests: `test_eval_metrics.py` (known-answer SDR, SI-SDR, segments, leakage), `test_eval_hq.py` (finds the inverse-variance weight; matches `EnsembleSeparator`), `test_eval_sets.py`, `test_eval_run.py` (all systems end to end, resume, merge, SAM unavailable, CLI); `test_api.py` and `pages.test.tsx` cover HQ off.

---

## Left to do

### Now
- [ ] One full song end to end in `make dev` on the Mac (real model). Record the time and peak memory here.
- [ ] The user asked for better guitar quality. Ideas, best first: a better source file (the test MP3 is 118 kbps), then
  newer guitar models. Judge by ear against the current stem.
- [ ] Read the becruily model card license.

### M1 follow-ups (small, do when needed)
- [ ] Progress granularity: msst reports only 0 → 1 per call (no hook into its tqdm), so RoFormer stages jump. Either accept it or chunk around msst ourselves. Check how it feels in the M2 UI with real models.

### M2 follow-ups (on the Mac; I couldn't do these in the cloud container)
- [x] `make frontend-setup`, `npx playwright install chromium`, then `make check e2e` (2026-12-11).
- [ ] Listen: 3 minutes at 70 % with two stems unmuted (hear any flam or echo = drift), loop wrap clicks, pitch unchanged at 50 %. If drift is audible, switch the engine to AudioBuffers + a SoundTouch AudioWorklet (PLAN.md fallback).
- [ ] Try Safari (the Mac default): `webkitPreservesPitch`, MediaElementSource, MP3 seeking.
- [ ] With real models: how coarse RoFormer progress feels (M1 follow-up), and stem loading time for a 10-minute song (5 × ~14 MB MP3).

### M4: deployment (not needed for now)
The app and the model both run on the Mac (D43), so there is nothing to host.

---

## Parked to-do lists (D42: don't pick these up unless the user asks)

### M0: finish (Colab first, then the Mac)
On Colab (free T4), with `notebooks/colab.ipynb`:
- [ ] Get the code there: push the repo to GitHub (private is fine, plus a `GH_TOKEN` Colab secret) or upload `git bundle create guitar-isolator.bundle --all` to Drive.
- [ ] Request access to `facebook/sam-audio-base` (and `-small`) on HF; add the `HF_TOKEN` Colab secret.
- [ ] Run steps 1–7. Fix whatever the install step breaks (SAM's deps on Colab: see MODELS.md, issue #79). Record the working pip commands back into `scripts/make_colab_notebook.py`.
- [x] Confirm the becruily filenames and stem name, copy SHA-256 hashes into MODELS.md (done on the Mac, 2026-12-11).
- [ ] Read the becruily and KimberleyJSN model card licenses.
- [ ] Step 7 with `LOAD_SAM_TEST`: does SAM base load in bf16 on the T4? Peak VRAM and RAM? Which submodules are big (span predictor, rankers)? Put unused ones in `drop_modules` in `config.colab.toml`. If base doesn't fit, try `sam-audio-small`.
- [ ] Put 3 songs in (band mix with electric + acoustic guitar, acoustic singer-songwriter, ukulele-led). Run step 11 (spike) with `SPIKE_MAX_SECONDS=60`, then on full songs for timings.
- [ ] Listen to the stems (Drive → spike-out) and fill in the "M0 results" table in MODELS.md.

On the Mac:
- [x] `make setup && make test` (Python 3.12 via uv). `torch.backends.mps.is_available()` is True.
- [x] `make fetch-models`. The local spike and MLX SAM are dropped: no model runs on the Mac (D41).

Then:
- [ ] Apply the M0 decisions in `config.toml` / `config.colab.toml`: `ukulele_source`, `chunk_s`, `dtype`, `drop_modules`, `output_mode`, `reranking_candidates`, SAM model size, SAM backend default. Update the cost section of PLAN.md §4 / DECISIONS with measured numbers.
- [ ] Optional (paid, for SAM inside the web app without the Colab round trip): deploy the GPU service (`make modal-deploy`) and run `make spike RUNS=sam` against it.

### M3: run the evaluation (your part; the tooling is done, see "Done" above)
- [ ] Get reference stems: request MoisesDB at music.ai/research and download it to the Mac, and/or record 3–6 songs as separate parts (`eval/testset/README.md`; the only ukulele ground truth).
- [ ] `uv run python -m app.evaluation prepare moisesdb ~/moisesdb --list`: check that the guitar types are recognised (no "unrecognised guitar track type" warnings; if there are, fix `classify_guitar_type` in `app/evaluation/sets.py`). Then `make eval-prepare SOURCE=moisesdb SRC=~/moisesdb SET=eval/sets/moisesdb10 ARGS="--limit 10 --excerpt 60"` (and `SOURCE=mine`).
- [ ] All systems on Colab (D41): upload `eval/sets/*` to Drive, notebook step 12 with `SYSTEMS=all` (optionally again with `SAM_OVERRIDE=output_mode=raw`, `chunk_s=20`).
- [ ] Merge: `make eval-report OUT="eval/out/moisesdb10 <colab eval-out folders>" ARGS="--dest eval/out/all"`. Give `report.md` to Claude, which then:
  - applies the recommendations (`guitar_model`, `hq_guitar.weights` or `hq_model = ""`, `split_prompt`, `ukulele_source`, SAM settings) to `config.toml` / `config.colab.toml`
  - fills in the "M3 results" table in MODELS.md, and records the decisions in DECISIONS.md
  - drops the "experimental" badge on ukulele if its scores and your ears agree

### M4: deployment (not started)
- [ ] Harden `RemoteSamBackend` (it already retries with backoff). Measure cold start. Report cost per audio minute.
- [x] Dockerfile + `compose.yaml` (one image, `api` and `worker`; weights in a volume, D44). 2026-12-12, OrbStack:
  arm64 image with stand-in models: upload → done → Range → zip, job kept across a restart, clean stop;
  `fetch-models` hashes match MODELS.md; the amd64 image builds and imports torch + msst (emulated).
- [ ] Run a real song in the container (CPU speed and memory unknown). Test `compose.gpu.yaml` on an NVIDIA box.
- [ ] Decide where the app runs after M4 (open question in PLAN.md §4). Default since D15: the app on the Mac; GPU work on Colab's free tier as batch runs imported into the app; Modal only if SAM must run from inside the app.

---

## Known gaps / tech debt
- M1: no auth, and the API binds to 127.0.0.1 by default (accounts are out of scope for v1). Don't expose it on a network as is.
- M1: the upload size cap is enforced by Content-Length and while copying, but Starlette has already spooled the whole multipart body by then (D25). Fine locally; put a proxy body limit in front for M4.
- M1: SSE polls SQLite every 0.5 s per open stream; fine for one user.
- M2: the player loads every stem's MP3 up front (`preload="auto"`): fine for 5 stems, wasteful on a slow connection.
- M2: `window.__giEngine` is exposed in every build (tests and debugging use it). Harmless for a local app; drop it if the app is ever hosted.
- M2: waveforms are not zoomable; mobile layout is usable, not polished.
- `MlxSamBackend` ignores `reranking_candidates` and `predict_spans`, which mlx-audio's `separate_long` doesn't take.
- `PeakMemory` doesn't read MLX memory directly (only RSS). Consider `mx.get_peak_memory()`.
- When `SamAudioSeparator` gets several targets in one call, it runs independent passes, so "other" can double-subtract. The pipeline always asks for one target per call.
- `MsstSeparator.device` reports the requested device ("auto") until the model is loaded.
- `fetch_models.py` imports `huggingface_hub.errors` (needs huggingface_hub ≥ 0.24, which is pinned).
- M3: with 10 songs, differences under about 0.3 dB are noise. The report shows medians and the song count, and the HQ verdict uses leave-one-out plus a 0.2 dB margin, but read small gaps as ties.
- M3: SDR doesn't capture everything you hear (SAM's `raw` output can sound cleaner yet score lower than `mask`). Listen to `--save-stems` output before changing `output_mode`. No perceptual metric (out of scope).
- M3: the eval holds a whole song × 5 references in memory (about 85 MB per stereo minute of float64 work arrays); fine for ≤ 10-minute songs on 12–16 GB machines. Use `--excerpt` to be safe on Colab.
- M3: the HQ grid only covers the two-member RoFormer + Demucs ensemble in config.toml. Adding a third member needs a grid over 2 weights (not built).
- `TorchSamBackend.load` builds the whole model on the CPU in float32 before moving it to the GPU in the chosen dtype. If Colab's ~12 GB of RAM can't hold that, look for a `torch_dtype`-style argument to `from_pretrained` (pass it via `load_kwargs`) or use `sam-audio-small`.
- `drop_modules` names are unverified: run `gi doctor --sam` on a GPU to see the real submodule names. Whether `model.separate` still works with the span predictor or rankers set to None is also unverified (community reports say stripping them works).
- The notebook's step 4 assumes Colab's torch is <2.12 or that pip may downgrade it to 2.11 (msst pins `<2.12`). If Colab's torchvision/torchaudio then mismatch, add explicit `torch==… torchvision==… torchaudio==…` pins to the notebook.
- On Colab the `!pip install -e .` puts the `app` package on the path; nothing else in the notebook imports project code in the kernel itself (everything runs as `!python ...` subprocesses), so no kernel restart is needed after install.

## UI redesign: Woodshed (2026-12-12, D47)

- [x] New name and mark, library home, add and help pages, song page in the song's finish, light and dark.
- [x] Songs kept until deleted.
- [x] Checked: ruff, pytest, Vitest, tsc, `make e2e`; headless Chromium at 1440, 390 and 320 px; the real app with one
  separated song loads and plays.
- [ ] Not checked: Firefox, Safari, a screen reader, listening by ear, the Docker image (rebuild with `make docker-up`).
