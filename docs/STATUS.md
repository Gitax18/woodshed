# Project status

Last updated: 2026-12-09. Update this file whenever a task is finished or a new one is found.

**Current milestone: M0 (CLI spike).** The code is written and its tests pass (77/77, with stand-in
and random-weight models). No real model has run yet: that happens next, on **Google Colab's free
GPU** (`notebooks/colab.ipynb`, see DECISIONS D15) and on the Mac.

Plan: [PLAN.md](PLAN.md) · Decisions and research findings: [DECISIONS.md](DECISIONS.md) ·
Models: [../MODELS.md](../MODELS.md)

---

## Verification state (read this first)

The code was written in a cloud container (Linux x86_64, Python 3.12, no GPU) whose network blocks
huggingface.co, the Demucs weight host and Colab. So far:

| Check | State |
|---|---|
| `uv sync --extra models --extra dev` (torch 2.11.0, torchaudio 2.11.0, msst 0.1.0) | ✅ Linux; `uv.lock` is universal and includes the macOS-only mlx-audio |
| `make test`: 77 tests, including the 4 `slow` ones that build random-weight RoFormer/htdemucs through real msst | ✅ pass on Linux/CPU (2026-12-09) |
| `make lint` (ruff, rule set pinned in pyproject) | ✅ pass |
| `python -m app.cli separate --fake ...` and `gi doctor --profile colab` | ✅ run by hand; stems, MP3s, job.json and zip written |
| `notebooks/colab.ipynb` | ⚠️ generated and syntax-checked; **never run on Colab** |
| `make setup` / `make test` on the Mac (MPS) | ❌ never run |
| `make fetch-models` (real downloads, hashes) | ❌ never run (network blocked here) |
| Any real model inference (RoFormer, Demucs, SAM) | ❌ never run |
| SAM Audio on a T4 (install, bf16, memory) | ❌ never run: the biggest open question, see MODELS.md |
| `modal deploy` of the GPU service | ❌ never run (now optional, see D15) |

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

---

## Left to do

### M0: finish (Colab first, then the Mac)
On Colab (free T4), with `notebooks/colab.ipynb`:
- [ ] Get the code there: push the repo to GitHub (private is fine, plus a `GH_TOKEN` Colab secret) or upload `git bundle create guitar-isolator.bundle --all` to Drive.
- [ ] Request access to `facebook/sam-audio-base` (and `-small`) on HF; add the `HF_TOKEN` Colab secret.
- [ ] Run steps 1–7. Fix whatever the install step breaks (SAM's deps on Colab: see MODELS.md, issue #79). Record the working pip commands back into `scripts/make_colab_notebook.py`.
- [ ] Step 6 fetches weights: confirm the becruily filenames and stem name (they came from a mirror), read the model card license, copy SHA-256 hashes from `models/manifest.json` (on Drive) into MODELS.md.
- [ ] Step 7 with `LOAD_SAM_TEST`: does SAM base load in bf16 on the T4? Peak VRAM and RAM? Which submodules are big (span predictor, rankers)? Put unused ones in `drop_modules` in `config.colab.toml`. If base doesn't fit, try `sam-audio-small`.
- [ ] Put 3 songs in (band mix with electric + acoustic guitar, acoustic singer-songwriter, ukulele-led). Run step 11 (spike) with `SPIKE_MAX_SECONDS=60`, then on full songs for timings.
- [ ] Listen to the stems (Drive → spike-out) and fill in the "M0 results" table in MODELS.md.

On the Mac:
- [ ] `make setup && make test` (Python 3.12 via uv). Confirm `torch.backends.mps.is_available()`.
- [ ] `make fetch-models`, then `make spike RUNS=local` on the same songs: RoFormer/Demucs on MPS, RTF, memory.
- [ ] Optional: `make spike RUNS=sam SAM_BACKEND=mlx` (is MLX SAM usable on 16 GB?).

Then:
- [ ] Apply the M0 decisions in `config.toml` / `config.colab.toml`: `ukulele_source`, `chunk_s`, `dtype`, `drop_modules`, `output_mode`, `reranking_candidates`, SAM model size, SAM backend default. Update the cost section of PLAN.md §4 / DECISIONS with measured numbers.
- [ ] Optional (paid, for SAM inside the web app without the Colab round trip): deploy the GPU service (`make modal-deploy`) and run `make spike RUNS=sam` against it.

### M1: backend + worker (not started)
Reuse: `app.audio.probe.validate`, `app.audio.io.decode`/`write_wav`, `app.pipeline.run_pipeline` (its progress callback is `(fraction, stage)`), `app.separators.Registry`, `PipelineOptions.output_stems`.
- [ ] `app/settings.py` (pydantic-settings: data dir, TTL, limits, config path) and `app/db.py` + `app/models.py` (SQLModel `Job`: id, status queued|running|done|error|cancelled, stage, progress, error, options JSON, filename, duration, created/started/finished). SQLite in WAL mode.
- [ ] `app/worker.py`: claim jobs atomically (`UPDATE … SET status='running' WHERE id=(SELECT … WHERE status='queued' ORDER BY created LIMIT 1) RETURNING …`). Write progress at most 2×/s. Catch errors into the row. Run the TTL sweeper every 10 min. Reset `running` jobs to `queued` or `error` on startup. One process, one job at a time.
- [ ] Encoding: MP3 is done (`app.audio.io.encode_mp3`, 192 kbps); add `app/audio/peaks.py` (`peaks.json` for wavesurfer). Store WAV PCM-24 + MP3 + peaks under `data/jobs/<id>/`.
- [ ] `app/api/`: the endpoints in PLAN.md §API. Stream uploads to disk with a size cap (413). Map `AudioValidationError.code` to 413/415/422. SSE polls the job row every 0.5 s. Zip is streamed. Downloads support Range. `GET /api/models` hides ukulele/split when no SAM backend is configured (`SamUnavailable`).
- [ ] Progress granularity: msst gives only 0 → 1 per call (no hook into its tqdm). Either accept coarse progress for RoFormer stages, or chunk around msst ourselves.
- [ ] Add `sqlmodel` and `pydantic-settings` to deps. Add `make dev` (API + worker + Vite) and `make worker`.
- [ ] **Import results from Colab:** `POST /api/jobs/import` takes a results folder/zip written by `app.cli separate` (`job.json` format `guitar-isolator-result` v1, see `cli.py`), creates a `done` job, and makes MP3s/peaks if missing. Then the M2 player works on stems separated on Colab. Also offer it from the upload page.
- [ ] Reuse `app.cli` pieces in the worker (`separate_one` writes the same layout; move shared code into `app/jobs/` rather than importing the CLI).
- [ ] Tests: API end to end with `Registry(fake=True)` (upload → job → stems → zip), import of a `app.cli` result zip, sweeper, validation rejects, worker crash recovery.

### M2: React frontend (not started)
- [ ] `frontend/` with Vite + React + TS. Upload page (targets, HQ, pre-clean); job page with an SSE progress bar.
- [ ] `audio/engine.ts`: one HTMLAudioElement per stem with `preservesPitch`, routed through GainNodes, plus a master clock that corrects drift over 30 ms. wavesurfer renders from `peaks.json` only. Solo/mute, A–B loop (Regions plugin), speed 50–100 %.
- [ ] Downloads (per stem WAV/MP3, zip). FastAPI serves `frontend/dist` in production. Playwright smoke test.
- [ ] Label ukulele "experimental" in the UI until M3 says otherwise.

### M3: evaluation + HQ mode (not started)
- [ ] `eval/metrics.py`: SDR (MDX-style), SI-SDR, median segment SDR, all in numpy. `eval/datasets.py`: MoisesDB (non-commercial; request at music.ai/research; its raw tracks label acoustic vs electric guitar) and your own `eval/testset/<song>/{guitar|ukulele}.wav + backing.wav`. Write `eval/testset/README.md` with recording instructions.
- [ ] `eval/run_eval.py --models … --dataset moisesdb|mine` writes CSV + markdown. Reuse `app.profiling.PeakMemory`.
- [ ] Grid-search the `hq_guitar` weights. Set the per-target defaults in `config.toml`. Keep HQ only if it beats both single models.

### M4: deployment (not started)
- [ ] Harden `RemoteSamBackend` (it already retries with backoff). Measure cold start. Report cost per audio minute.
- [ ] Dockerfile (one image, `api` and `worker` commands; CPU base, with a CUDA variant).
- [ ] Decide where the app runs after M4 (open question in PLAN.md §4). Default since D15: the app on the Mac; GPU work on Colab's free tier as batch runs imported into the app; Modal only if SAM must run from inside the app.

---

## Known gaps / tech debt
- `MlxSamBackend` ignores `reranking_candidates` and `predict_spans`, which mlx-audio's `separate_long` doesn't take.
- `PeakMemory` doesn't read MLX memory directly (only RSS). Consider `mx.get_peak_memory()`.
- When `SamAudioSeparator` gets several targets in one call, it runs independent passes, so "other" can double-subtract. The pipeline always asks for one target per call.
- `MsstSeparator.device` reports the requested device ("auto") until the model is loaded.
- `fetch_models.py` imports `huggingface_hub.errors` (needs huggingface_hub ≥ 0.24, which is pinned).
- The `eval/` directory is empty (M3).
- `TorchSamBackend.load` builds the whole model on the CPU in float32 before moving it to the GPU in the chosen dtype. If Colab's ~12 GB of RAM can't hold that, look for a `torch_dtype`-style argument to `from_pretrained` (pass it via `load_kwargs`) or use `sam-audio-small`.
- `drop_modules` names are unverified: run `gi doctor --sam` on a GPU to see the real submodule names. Whether `model.separate` still works with the span predictor or rankers set to None is also unverified (community reports say stripping them works).
- The notebook's step 4 assumes Colab's torch is <2.12 or that pip may downgrade it to 2.11 (msst pins `<2.12`). If Colab's torchvision/torchaudio then mismatch, add explicit `torch==… torchvision==… torchaudio==…` pins to the notebook.
- On Colab the `!pip install -e .` puts the `app` package on the path; nothing else in the notebook imports project code in the kernel itself (everything runs as `!python ...` subprocesses), so no kernel restart is needed after install.
