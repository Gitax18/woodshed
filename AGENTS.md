# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, …) working in this repo. Humans should start
with README.md.

## What this is

A web app that isolates **guitar** (all guitars, optionally split into acoustic and electric) and
**ukulele** stems from songs, plus a "rest of the mix" backing track, for practice. It has a Python
backend (FastAPI, coming in M1) and a small React frontend (coming in M2). Models: becruily
Mel-Band RoFormer guitar (primary), Demucs htdemucs_6s (baseline), Meta SAM Audio (ukulele and the
acoustic/electric split, text-prompted, CUDA), and Kim's vocal RoFormer (optional pre-clean).

## Read before working

1. **docs/STATUS.md**: what's done, what's left, what has *not* been verified yet. Always read it first.
2. **docs/PLAN.md**: the approved end-to-end plan (milestones M0–M4, architecture, API, risks).
3. **docs/DECISIONS.md**: decisions made since the plan, and research findings with sources. It wins over PLAN.md.
4. **MODELS.md**: checkpoints, licenses, hashes, verification status, and the M0 results table.

## Commands

```bash
make setup          # uv sync (torch, msst; mlx-audio on macOS)
make test           # pytest (all); `make test-fast` skips @slow (random-weight msst models)
make lint           # ruff
make fetch-models   # download weights to models/ (git-ignored), record SHA-256
make spike-fake     # M0 spike with stand-in models (no weights)
make spike RUNS=local|sam|all [SAM_BACKEND=remote|mlx|torch|none]
uv run python spike/run_models.py --list
make gpu-serve      # SAM HTTP service on a CUDA box;  make modal-deploy  # same on Modal
```

There's no Docker in dev: Docker on macOS can't use MPS. `PYTORCH_ENABLE_MPS_FALLBACK=1` is
exported by the Makefile.

## Layout

```
config.toml                 model registry ([models.*], kind = msst|sam|ensemble|fake) + [pipeline] defaults
backend/app/config.py       load_config(): ${VAR:-default} expansion, paths relative to config file
backend/app/audio/          probe.py (ffprobe validation), io.py (ffmpeg decode, write_wav), dsp.py, chunking.py
backend/app/separators/     base.py (contract), msst.py, sam_audio.py, sam_backends.py, remote.py,
                            ensemble.py, fake.py, registry.py (Registry(cfg, fake=, sam_backend=, device=))
backend/app/pipeline/run.py PipelineOptions, plan_stages, run_pipeline (the separation tree)
backend/app/profiling.py    PeakMemory (RSS/MPS/CUDA), Timer
backend/gpu_service/        server.py (FastAPI /health, /separate), modal_app.py
backend/tests/              pytest; tests import `app.*` and `gpu_service.*`
spike/run_models.py         M0 spike;  scripts/fetch_models.py  weight downloader
configs/                    vendored MSST YAML configs (MIT, keep attribution headers)
docs/                       PLAN.md, STATUS.md, DECISIONS.md
```

Planned (not created yet): `backend/app/{settings,db,models,worker}.py`, `backend/app/api/`,
`backend/app/audio/{encode,peaks}.py` (M1), `frontend/` (M2), `eval/` (M3), `Dockerfile` (M4).

## Invariants: don't break these

- **Separator contract** (`separators/base.py`): input is (2, N) float32 at 44.1 kHz.
  `separate(audio, targets)` returns `{target: (2, N), ..., "other": input − Σ targets}`. `"other"`
  is reserved. Subclasses implement `_separate` (targets only), `_load` and `_unload`. `load()` is
  idempotent and also happens lazily.
- **Partition identity:** the pipeline's stems add back up to the mix exactly (`guitar + ukulele + rest == mix`,
  `electric_guitar + acoustic_guitar == guitar`). Tests check this for every option combination.
- **Heavy imports are deferred** (torch, msst, sam_audio, mlx). They live inside `load()` or the functions
  that need them, so `app.*` imports cheaply and the GPU image only needs numpy, soxr and fastapi.
- **SAM**: mono 48 kHz internally. The default `output_mode = "mask"` applies SAM's estimate as a soft
  T-F mask to the stereo input (see DECISIONS D6). One SAM pass per target.
- **New models go through config.toml + the registry**, never hard-coded in the pipeline. Document every new
  checkpoint in MODELS.md (source, files, SHA-256, license, status V / V\* / A).
- Model weights (`models/`), job data (`data/`), spike output and test songs are git-ignored. Never commit them.

## Conventions

- Python ≥ 3.11 (3.12 recommended), uv for dependencies (`uv add`, keep `uv.lock` committed). Ruff, line length 110.
- Type hints and `from __future__ import annotations`. Small modules, numpy arrays channels-first.
- Tests use `Registry(cfg, fake=True)` and `FakeSamBackend`, so they need no weights or GPU. Tests that need
  torch/msst are marked `@pytest.mark.slow` and use random weights.
- When you finish or discover a task, update **docs/STATUS.md**. When you change a design decision, add an entry to
  **docs/DECISIONS.md**. When you learn a fact about a model, put it in **MODELS.md**.
- Don't put secrets in files. `HF_TOKEN`, `GPU_SERVICE_TOKEN` and `GPU_SERVICE_URL` come from the environment
  (see `.env.example`).

## Environment notes

- Target dev machine: MacBook Air M5, 16 GB, no CUDA. msst uses MPS automatically.
  SAM Audio needs CUDA (rented GPU via `backend/gpu_service`) or the experimental MLX backend.
- `facebook/sam-audio-base` is gated on Hugging Face: request access, then run `hf auth login`.
