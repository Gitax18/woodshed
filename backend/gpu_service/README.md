# SAM Audio GPU service

SAM Audio needs a CUDA GPU. The official code calls `.cuda()`, and installing it on macOS reportedly
fails on xformers. This service runs SAM on a rented GPU. Your Mac sends it mono 48 kHz windows over
HTTPS (`SAM_BACKEND=remote`). The wire format is described in `backend/app/separators/remote.py`.

**Optional since DECISIONS D15:** the default way to run SAM is Google Colab's free tier, inside
`notebooks/colab.ipynb`. Don't host this service on Colab's free tier: its rules restrict remote proxies
and web UIs, and the runtime can be terminated. Use this service only on a paid GPU (Modal, RunPod, …)
when SAM must be called from the web app directly.

Before anything else, request access to `facebook/sam-audio-base` on Hugging Face and create a
read token.

## Option A: Modal (recommended; scales to zero)

See the header of `modal_app.py` for the one-time secret setup, then run `make modal-deploy`.
Locally:

```bash
export SAM_BACKEND=remote
export GPU_SERVICE_URL=https://<your-workspace>--guitar-isolator-sam-web.modal.run
export GPU_SERVICE_TOKEN=<the token you put in the Modal secret>
make spike RUNS=sam
```

## Option B: any CUDA box (RunPod, Lambda, …)

```bash
git clone <this repo> && cd guitar-isolator
uv sync --extra dev
uv pip install -r requirements/sam-cuda.txt
hf auth login                                  # account with SAM Audio access
export GPU_SERVICE_TOKEN=$(openssl rand -hex 24)
make gpu-serve                                 # listens on :8001
```

Expose port 8001 over HTTPS (for example with the provider's HTTP proxy) and point
`GPU_SERVICE_URL` at it.

### Or run the SAM part of the spike directly on the box

For M0 measurements without the network hop, copy the test songs to the box and run:

```bash
make spike RUNS=sam SAM_BACKEND=torch          # or: uv run python spike/run_models.py --runs sam --sam-backend torch songs/*
```

The `ukulele_absorption` and `pipeline_full` runs also need the local models: run
`make setup fetch-models` on the box first. msst uses CUDA there.
