"""Deploy the SAM Audio service on Modal (scales to zero, billed per second).

One-time setup (local machine):
    uv run --with modal modal setup
    uv run --with modal modal secret create sam-audio HF_TOKEN=hf_... GPU_SERVICE_TOKEN=$(openssl rand -hex 24)
Deploy (from the repo root):
    make modal-deploy        # = cd backend && uv run --with modal modal deploy -m gpu_service.modal_app
Then set GPU_SERVICE_URL (printed by Modal) and GPU_SERVICE_TOKEN locally and use SAM_BACKEND=remote.

Not yet run against Modal: written against Modal's 1.x API (App, Image.add_local_python_source,
@modal.asgi_app, scaledown_window, @modal.concurrent). Check it with the first deploy in M0.
"""

import modal

SAM_AUDIO_COMMIT = "bb4c6999d2677c7402360e426afc01ddfad6dce0"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        f"sam_audio @ git+https://github.com/facebookresearch/sam-audio@{SAM_AUDIO_COMMIT}",
        "fastapi>=0.115", "numpy", "soxr>=0.3.7", "httpx", "psutil", "soundfile",
    )
    .env({"HF_HOME": "/cache/hf"})
    .add_local_python_source("app", "gpu_service")
)
hf_cache = modal.Volume.from_name("sam-audio-hf-cache", create_if_missing=True)
app = modal.App("guitar-isolator-sam")


@app.function(
    image=image,
    gpu="L4",                      # 24 GB; SAM base needs roughly 8-11 GB for short windows
    timeout=900,
    scaledown_window=300,          # stay warm 5 min after the last request, then scale to zero
    secrets=[modal.Secret.from_name("sam-audio")],  # HF_TOKEN, GPU_SERVICE_TOKEN
    volumes={"/cache": hf_cache},  # keep the checkpoint between cold starts
)
@modal.concurrent(max_inputs=4)    # requests queue on the server's GPU lock; /health stays responsive
@modal.asgi_app()
def web():
    from gpu_service.server import create_default_app

    return create_default_app()
