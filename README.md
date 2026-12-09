# guitar-isolator

Isolate guitar and ukulele stems from songs to practise with, plus a "rest of the mix" backing
track. The models are open: becruily's Mel-Band RoFormer guitar model, Demucs htdemucs_6s, and Meta
SAM Audio for ukulele and the acoustic/electric split. All of them sit behind one `Separator`
interface (`backend/app/separators`), so they can be swapped, compared or combined from `config.toml`.

**Status: M0 (CLI spike).** The code is written and its tests pass; no real model has run yet. The
models run on **Google Colab's free GPU** (see below) or on the Mac. The web app (M1 FastAPI +
worker, M2 React UI) comes next.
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
   to your computer and stay on Drive under `guitar-isolator/results/`.

The notebook follows Colab's free-tier rules: it starts no web server, tunnel or remote UI
(DECISIONS D15). SAM base on a 15 GB T4 is unverified: the notebook's last cell lists what to try if it
runs out of memory. The same command works anywhere:

```bash
python -m app.cli doctor                                   # what this machine can run
python -m app.cli separate song.mp3 --ukulele --split --mp3 --zip
python -m app.cli separate --profile colab songs/*         # Colab settings (config.colab.toml)
```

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
backend/app/cli.py       `gi separate` / `gi doctor` (python -m app.cli)
config.colab.toml        profile for Colab's free T4 (merged over config.toml)
notebooks/colab.ipynb    Colab notebook (generated by scripts/make_colab_notebook.py)
requirements/            sam-cuda.txt: pinned SAM Audio install for CUDA machines
spike/run_models.py      M0 spike
scripts/fetch_models.py  weight downloader with SHA-256 manifest
```
