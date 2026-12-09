# Project status

Last updated: 2026-12-09. Update this file whenever a task is finished or a new one is found.

**Current milestone: M0 (CLI spike). The code is written but has never been run.** The first job on
a new machine is to run the tests and fix what fails (see "Next steps" below).

Plan: [PLAN.md](PLAN.md) · Decisions and research findings: [DECISIONS.md](DECISIONS.md) ·
Models: [../MODELS.md](../MODELS.md)

---

## Verification state (read this first)

The code was written in a cloud container (Linux x86_64, no GPU) that could not reach
huggingface.co, the Demucs weight host or download.pytorch.org. That container's permission policy
also blocked running Python in the project venv. So far:

| Check | State |
|---|---|
| All `.py` files compile (`python -m py_compile`) | ✅ done |
| `config.toml` parses | ✅ done |
| `uv sync --extra models --extra dev` resolved and installed (torch 2.11, msst 0.1.0) | ✅ done on Linux; `uv.lock` is universal and includes the macOS-only mlx-audio |
| `make test` (pytest) | ❌ **never run** |
| `make spike-fake` | ❌ never run |
| `make fetch-models` (real downloads, hashes) | ❌ never run |
| Any real model inference (RoFormer, Demucs, SAM) | ❌ never run |
| `modal deploy` of the GPU service | ❌ never run |

The test assertions most likely to need adjusting on the first run:
- `test_sam_separator_chunks_and_partitions` assumes soxr returns exactly 96000 samples for 2 s at 44.1 kHz resampled to 48 kHz.
- `test_msst_random_weights.py` shrinks the vendored KJ config with regexes. msst may need config keys that were removed or renamed.
- `test_remote_backend_reports_auth_failure` matches "401" in the exception text.

---

## Done

### M0: CLI spike (code complete, unverified)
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

---

## Left to do

### M0: finish (on the Mac, then a GPU box)
- [ ] `make setup` on the Mac (Python 3.12 via uv). Confirm `torch.backends.mps.is_available()`.
- [ ] `make test` and fix failures. Then `make spike-fake` on any audio file.
- [ ] `make fetch-models`. Confirm the becruily filenames and stem name (the config and stem map in `config.toml` came from a mirror). Read the model card license. Copy the SHA-256 hashes into MODELS.md.
- [ ] Put 3 songs in `spike/songs/`: a band mix with electric and acoustic guitar, an acoustic singer-songwriter track, and a ukulele-led song. Run `make spike RUNS=local`.
- [ ] Request access to `facebook/sam-audio-base` on HF. Try `make spike RUNS=sam SAM_BACKEND=mlx` on the Mac (does it fit in 16 GB? how fast is it?).
- [ ] Deploy the GPU service (Modal: `make modal-deploy`; fix the Modal API if needed) or use a RunPod box. Run `make spike RUNS=sam` against it. Record the SAM RTF and VRAM on an L4.
- [ ] Listen to the outputs and fill in the "M0 results" table in MODELS.md:
  - MPS works for RoFormer and Demucs?
  - Does the guitar model absorb the ukulele?
  - Best `chunk_s`; are chunk seams audible?
  - Mask vs raw output.
  - Do reranking and span prediction help?
  - Is MLX SAM viable?
- [ ] Apply the M0 decisions in `config.toml`: `ukulele_source`, `chunk_s`, `output_mode`, `reranking_candidates`, SAM backend default. Update the cost estimate in PLAN.md §4 with the measured RTF.

### M1: backend + worker (not started)
Reuse: `app.audio.probe.validate`, `app.audio.io.decode`/`write_wav`, `app.pipeline.run_pipeline` (its progress callback is `(fraction, stage)`), `app.separators.Registry`, `PipelineOptions.output_stems`.
- [ ] `app/settings.py` (pydantic-settings: data dir, TTL, limits, config path) and `app/db.py` + `app/models.py` (SQLModel `Job`: id, status queued|running|done|error|cancelled, stage, progress, error, options JSON, filename, duration, created/started/finished). SQLite in WAL mode.
- [ ] `app/worker.py`: claim jobs atomically (`UPDATE … SET status='running' WHERE id=(SELECT … WHERE status='queued' ORDER BY created LIMIT 1) RETURNING …`). Write progress at most 2×/s. Catch errors into the row. Run the TTL sweeper every 10 min. Reset `running` jobs to `queued` or `error` on startup. One process, one job at a time.
- [ ] Encoding: `app/audio/encode.py` (MP3 192 kbps via ffmpeg) and `app/audio/peaks.py` (`peaks.json` for wavesurfer). Store WAV PCM-24 + MP3 + peaks under `data/jobs/<id>/`.
- [ ] `app/api/`: the endpoints in PLAN.md §API. Stream uploads to disk with a size cap (413). Map `AudioValidationError.code` to 413/415/422. SSE polls the job row every 0.5 s. Zip is streamed. Downloads support Range. `GET /api/models` hides ukulele/split when no SAM backend is configured (`SamUnavailable`).
- [ ] Progress granularity: msst gives only 0 → 1 per call (no hook into its tqdm). Either accept coarse progress for RoFormer stages, or chunk around msst ourselves.
- [ ] Add `sqlmodel` and `pydantic-settings` to deps. Add `make dev` (API + worker + Vite) and `make worker`.
- [ ] Tests: API end to end with `Registry(fake=True)` (upload → job → stems → zip), sweeper, validation rejects, worker crash recovery.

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
- [ ] Decide where the app runs after M4 (open question in PLAN.md §4).

---

## Known gaps / tech debt
- `MlxSamBackend` ignores `reranking_candidates` and `predict_spans`, which mlx-audio's `separate_long` doesn't take.
- `PeakMemory` doesn't read MLX memory directly (only RSS). Consider `mx.get_peak_memory()`.
- When `SamAudioSeparator` gets several targets in one call, it runs independent passes, so "other" can double-subtract. The pipeline always asks for one target per call.
- `MsstSeparator.device` reports the requested device ("auto") until the model is loaded.
- `fetch_models.py` imports `huggingface_hub.errors` (needs huggingface_hub ≥ 0.24, which is pinned).
- The `eval/` directory is empty (M3).
