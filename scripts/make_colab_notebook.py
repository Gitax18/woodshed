"""Generate notebooks/colab.ipynb from the cells below (edit here, not in the .ipynb).

    python scripts/make_colab_notebook.py          # or: make colab-notebook

The notebook runs the whole pipeline on a Google Colab free-tier GPU (a T4): it installs the
package, fetches weights, then calls `python -m app.cli separate` and `spike/run_models.py` as
subprocesses (so a crash or out-of-memory error never kills the notebook and GPU memory is freed
after every command). It serves nothing over the network: see docs/DECISIONS.md D15.
A test (backend/tests/test_colab.py) fails if the committed notebook differs from this output.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab.ipynb"

INTRO = """\
# Guitar & Ukulele Isolator on Google Colab (free GPU)

This notebook runs the separation models on Colab's free GPU (usually an NVIDIA T4, 15 GB):
the guitar RoFormer, Demucs, the vocal model and **SAM Audio** (ukulele and acoustic/electric split).
You upload songs, it writes 24-bit WAV + MP3 stems and a `job.json` per song, zipped for download.

**Before you start**
1. *Runtime → Change runtime type → T4 GPU.*
2. Request access to [`facebook/sam-audio-base`](https://huggingface.co/facebook/sam-audio-base) on Hugging Face,
   create a read token, and add it as a Colab secret named `HF_TOKEN` (key icon on the left; allow notebook access).
   Only SAM needs it; guitar-only runs work without.
3. Get the code here: put this repo on GitHub (private is fine: add a `GH_TOKEN` secret), **or** upload
   `guitar-isolator.bundle` (made with `git bundle create guitar-isolator.bundle --all`) to Google Drive.

Run the cells in order (*Runtime → Run all* works after step 1). Steps 1–7 take about 5–10 minutes the first time.

**Free-tier rules this notebook follows:** everything runs inside the notebook; it starts no web server,
tunnel or remote UI (Colab's free tier disallows those). Keep the tab open: idle or long sessions are
disconnected, and a GPU is not always available. Weights and results go to Google Drive so a new session
picks up where the last one stopped.
"""

SETTINGS = """\
#@title 1. Settings { display-mode: "form" }
#@markdown Where the code comes from: a GitHub URL, or a git bundle on your Google Drive (path inside My Drive).
REPO_URL = ""  #@param {type:"string"}
BUNDLE_ON_DRIVE = "guitar-isolator/guitar-isolator.bundle"  #@param {type:"string"}
BRANCH = "main"  #@param {type:"string"}
#@markdown Keep weights and results on Google Drive (recommended: a new session then skips the downloads).
USE_DRIVE = True  #@param {type:"boolean"}
DRIVE_FOLDER = "guitar-isolator"  #@param {type:"string"}
#@markdown The SAM checkpoint is several GB; caching it on Drive uses that much of your Drive quota.
CACHE_SAM_ON_DRIVE = False  #@param {type:"boolean"}
#@markdown Use `small` if `base` runs out of GPU memory.
SAM_MODEL = "facebook/sam-audio-base"  #@param ["facebook/sam-audio-base", "facebook/sam-audio-small"]
"""

GPU_CHECK = """\
#@title 2. Check the GPU
import subprocess, sys
print("Python", sys.version.split()[0])
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
if gpu.returncode != 0:
    raise RuntimeError("No GPU. Runtime > Change runtime type > T4 GPU, then run all cells again.")
print("GPU", gpu.stdout.strip())
"""

GET_CODE = """\
#@title 3. Connect Google Drive and get the code
import os, pathlib, shutil, subprocess
REPO = pathlib.Path("/content/guitar-isolator")
MY_DRIVE = pathlib.Path("/content/drive/MyDrive")
DRIVE = None
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE = MY_DRIVE / DRIVE_FOLDER
    DRIVE.mkdir(parents=True, exist_ok=True)

def secret(name):
    \"\"\"A Colab secret (key icon on the left), or None.\"\"\"
    try:
        from google.colab import userdata
        return userdata.get(name)
    except Exception:
        return None

if not REPO.exists():
    if REPO_URL:
        source = url = REPO_URL
        token = secret("GH_TOKEN")  # only needed for a private GitHub repo
        if token and url.startswith("https://github.com/"):
            url = url.replace("https://", f"https://x-access-token:{token}@", 1)
    elif USE_DRIVE and BUNDLE_ON_DRIVE:
        source = url = str(MY_DRIVE / BUNDLE_ON_DRIVE)
    else:
        raise RuntimeError("Set REPO_URL, or USE_DRIVE and BUNDLE_ON_DRIVE, in step 1.")
    done = subprocess.run(["git", "clone", "--branch", BRANCH, url, str(REPO)], capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git clone of {source} failed:\\n" + done.stderr.replace(url, source))
os.chdir(REPO)
!git log --oneline -1
"""

INSTALL = """\
#@title 4. Install (3–5 minutes)
#@markdown pip may print dependency-conflict warnings about packages this notebook doesn't use (tensorflow,
#@markdown protobuf, ...): they are harmless here. If the last line fails, use Runtime → Restart session
#@markdown and run steps 1, 3, 4 again.
!pip install -q -e ".[models]" 2>&1 | tail -n 5
!pip install -q -r requirements/sam-cuda.txt 2>&1 | tail -n 5
!python -c "import torch, msst, sam_audio; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
"""

ENV = """\
#@title 5. Token, profile and caches
os.environ["GI_PROFILE"] = "colab"        # config.colab.toml: SAM runs here, T4-sized windows, bf16
os.environ["SAM_MODEL_ID"] = SAM_MODEL
token = secret("HF_TOKEN")
if token:
    os.environ["HF_TOKEN"] = token
else:
    print(f"No HF_TOKEN secret: SAM Audio ({SAM_MODEL}) will fail. Guitar-only runs still work.")
if DRIVE:
    weights = DRIVE / "models"
    weights.mkdir(exist_ok=True)
    if not (REPO / "models").exists():
        (REPO / "models").symlink_to(weights)     # weights persist on Drive between sessions
    if CACHE_SAM_ON_DRIVE:
        os.environ["HF_HOME"] = str(DRIVE / "hf-cache")
RESULTS = DRIVE / "results" if DRIVE else REPO / "results"
SONGS = REPO / "songs_in"
SONGS.mkdir(exist_ok=True)
print("results ->", RESULTS)
"""

FETCH = """\
#@title 6. Download model weights (first time: a few minutes; cached on Drive afterwards)
!python scripts/fetch_models.py --sam
"""

DOCTOR = """\
#@title 7. Check everything
#@markdown Tick to also load SAM once and print its memory use and submodule sizes (about 1–3 minutes).
LOAD_SAM_TEST = False  #@param {type:"boolean"}
!python -m app.cli doctor {"--sam" if LOAD_SAM_TEST else ""}
"""

SONGS_MD = """\
## Separate songs
Upload files (MP3, WAV, FLAC or M4A, up to 10 minutes), or name a folder in your Drive that holds them.
"""

ADD_SONGS = """\
#@title 8. Add songs
SONGS_FOLDER_ON_DRIVE = ""  #@param {type:"string"}
AUDIO = {".mp3", ".wav", ".flac", ".m4a"}
if SONGS_FOLDER_ON_DRIVE:
    for f in sorted((MY_DRIVE / SONGS_FOLDER_ON_DRIVE).iterdir()):
        if f.suffix.lower() in AUDIO:
            shutil.copy(f, SONGS / f.name)
else:
    from google.colab import files
    for name, data in files.upload().items():
        (SONGS / name).write_bytes(data)
        pathlib.Path(name).unlink(missing_ok=True)   # files.upload() also saves a copy in the current folder
print("\\n".join(p.name for p in sorted(SONGS.iterdir())) or "no songs yet")
"""

SEPARATE = """\
#@title 9. Separate
GUITAR = True  #@param {type:"boolean"}
UKULELE = False  #@param {type:"boolean"}
SPLIT_ACOUSTIC_ELECTRIC = False  #@param {type:"boolean"}
HQ = False  #@param {type:"boolean"}
VOCAL_PRECLEAN = False  #@param {type:"boolean"}
#@markdown 0 = whole song; e.g. 30 for a quick test.
MAX_SECONDS = 0  #@param {type:"number"}
import shlex, time
RUN_STARTED = time.time()
songs = [str(p) for p in sorted(SONGS.iterdir()) if p.suffix.lower() in AUDIO]
flags = [f for f, on in [("--no-guitar", not GUITAR), ("--ukulele", UKULELE), ("--split", SPLIT_ACOUSTIC_ELECTRIC),
                         ("--hq", HQ), ("--preclean", VOCAL_PRECLEAN)] if on]
if MAX_SECONDS:
    flags += ["--max-seconds", str(MAX_SECONDS)]
cmd = shlex.join(["python", "-m", "app.cli", "separate", "--out", str(RESULTS), "--mp3", "--zip", *flags, *songs])
!{cmd}
"""

DOWNLOAD = """\
#@title 10. Download this run's zips (they are also in Drive, under results/)
from google.colab import files
for z in sorted(RESULTS.glob("*.zip")):
    if z.stat().st_mtime >= RUN_STARTED:
        files.download(str(z))
"""

SPIKE_MD = """\
## M0 spike: measure every model on this GPU
Runs each model and variant (RoFormer, Demucs, pre-clean, HQ, SAM prompts, window lengths, reranking,
span prediction, ukulele absorption, the full pipeline) on the songs from step 8 and writes
`summary.md` with time, real-time factor and peak memory. Copy the rows into `MODELS.md` on your Mac,
and listen to the stems in the `spike-out` folder on Drive.
"""

SPIKE = """\
#@title 11. Run the spike
RUNS = "all"  #@param ["all", "local", "sam"]
SPIKE_MAX_SECONDS = 60  #@param {type:"number"}
SPIKE_OUT = DRIVE / "spike-out" if DRIVE else REPO / "spike" / "out"
songs = [str(p) for p in sorted(SONGS.iterdir()) if p.suffix.lower() in AUDIO]
extra = ["--max-seconds", str(SPIKE_MAX_SECONDS)] if SPIKE_MAX_SECONDS else []
cmd = shlex.join(["python", "spike/run_models.py", "--runs", RUNS, "--out", str(SPIKE_OUT), *extra, *songs])
!{cmd}
print((SPIKE_OUT / "summary.md").read_text())
"""

EVAL_MD = """\
## M3: evaluate the models against reference stems
This needs an **eval set**: songs with their true stems. Make it on your Mac with `make eval-prepare`, from
MoisesDB or from stems you recorded yourself (see `eval/testset/README.md`), then upload the set folder
(for example `eval-sets/moisesdb10`) into your Drive folder from step 1. Each song's results are saved to
Drive (`eval-out/`) as soon as they exist, so after a disconnect, run steps 1–5 again and then this cell:
it continues where it stopped. Send the report it prints (also `report.md` in `eval-out/`) back to Claude.
"""

EVAL = """\
#@title 12. Evaluate
EVAL_SET_ON_DRIVE = "guitar-isolator/eval-sets/moisesdb10"  #@param {type:"string"}
#@markdown `local` = RoFormer, Demucs, vocal pre-clean and the HQ blend; `sam` = acoustic/electric split and ukulele.
SYSTEMS = "all"  #@param ["all", "local", "sam", "split,split_acoustic,split_oracle", "ukulele,ukulele_other"]
#@markdown Optional SAM setting to compare (rows are tagged), e.g. `output_mode=raw` or `chunk_s=20`. Normally empty.
SAM_OVERRIDE = ""  #@param {type:"string"}
SAVE_STEMS = False  #@param {type:"boolean"}
import re, shlex
if not DRIVE:
    raise RuntimeError("The evaluation reads its set from Google Drive: set USE_DRIVE in step 1.")
eval_set = MY_DRIVE / EVAL_SET_ON_DRIVE
if not (eval_set / ".").is_dir():
    raise FileNotFoundError(f"{eval_set} not found: upload the folder made by `make eval-prepare` to Drive")
tag = "-" + re.sub(r"[^A-Za-z0-9._-]+", "-", SAM_OVERRIDE) if SAM_OVERRIDE else ""
EVAL_OUT = DRIVE / "eval-out" / (eval_set.name + tag)
cmd = ["python", "-m", "app.evaluation", "run", str(eval_set), "--systems", SYSTEMS, "--out", str(EVAL_OUT)]
cmd += ["--sam-override", SAM_OVERRIDE] if SAM_OVERRIDE else []
cmd += ["--save-stems"] if SAVE_STEMS else []
!{shlex.join(cmd)}
print((EVAL_OUT / "report.md").read_text())
"""

TROUBLE = """\
## If something goes wrong
- **CUDA out of memory in SAM.** The code already halves the window down to 5 s. Then, in step 5, add
  `os.environ["SAM_CHUNK_S"] = "5"`; or choose `facebook/sam-audio-small` in step 1; or run step 7 with
  `LOAD_SAM_TEST` to see SAM's submodule sizes and list unused ones under `drop_modules` in `config.colab.toml`.
- **bfloat16 errors on the T4.** Add `os.environ["SAM_DTYPE"] = "float32"` in step 5 (uses about twice the
  memory: pair it with `sam-audio-small`). float16 is reported to break separation.
- **System RAM runs out while SAM loads** (about 12 GB on the free tier): use `sam-audio-small`.
- **Session disconnected.** Run steps 1–5 again; weights on Drive are reused, finished songs stay in results/,
  and step 12 continues the evaluation where it stopped.
- **No GPU available.** Free GPUs are not guaranteed: try again later. Guitar-only runs work on the CPU (slowly).
- **`sam_audio` import fails after install.** Runtime → Restart session, then steps 1, 3, 4 again.
"""

CELLS = [("markdown", INTRO), ("code", SETTINGS), ("code", GPU_CHECK), ("code", GET_CODE), ("code", INSTALL),
         ("code", ENV), ("code", FETCH), ("code", DOCTOR), ("markdown", SONGS_MD), ("code", ADD_SONGS),
         ("code", SEPARATE), ("code", DOWNLOAD), ("markdown", SPIKE_MD), ("code", SPIKE), ("markdown", EVAL_MD), ("code", EVAL),
         ("markdown", TROUBLE)]


def cell(kind: str, text: str) -> dict:
    lines = text.rstrip("\n").split("\n")
    source = [line + "\n" for line in lines[:-1]] + [lines[-1]]
    c = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def build() -> str:
    nb = {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4", "name": "colab.ipynb"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": [cell(k, t) for k, t in CELLS],
    }
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    text = build()
    if argv and "--check" in argv:
        current = OUT.read_text() if OUT.exists() else ""
        if current != text:
            print(f"{OUT} is out of date: run `python scripts/make_colab_notebook.py`")
            return 1
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
