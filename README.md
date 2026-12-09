# guitar-isolator

Isolate guitar and ukulele stems from songs to practise with, plus a "rest of the mix" backing
track. The models are open: becruily's Mel-Band RoFormer guitar model, Demucs htdemucs_6s, and Meta
SAM Audio for ukulele and the acoustic/electric split. All of them sit behind one `Separator`
interface (`backend/app/separators`), so they can be swapped, compared or combined from `config.toml`.

**Status: M0 (CLI spike). The code is written but not yet run.** The web app (M1 FastAPI + worker,
M2 React UI) comes next.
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
| `torch` | official code, on a CUDA machine | for running the spike on the GPU box itself |
| `none` | disabled | ukulele and split runs are skipped |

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
spike/run_models.py      M0 spike
scripts/fetch_models.py  weight downloader with SHA-256 manifest
```
