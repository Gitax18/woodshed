# Run everything natively (no Docker in dev: Docker on macOS has no MPS access).
SHELL := /bin/bash
UV ?= uv
EXTRAS := --extra models --extra dev
ifeq ($(shell uname -s),Darwin)
EXTRAS += --extra mlx
endif
# Let unsupported MPS ops fall back to CPU instead of crashing.
export PYTORCH_ENABLE_MPS_FALLBACK := 1

SONGS ?= $(wildcard spike/songs/*)
RUNS ?= all

.PHONY: help setup fetch-models fetch-sam spike spike-fake test test-fast lint gpu-serve modal-deploy

help:
	@echo "setup         install Python deps (torch, msst; mlx-audio on macOS)"
	@echo "fetch-models  download local model weights into models/ and record SHA-256"
	@echo "fetch-sam     pre-download the gated SAM Audio checkpoint (needs HF access + HF_TOKEN)"
	@echo "spike         M0: run every model on SONGS (default: spike/songs/*), RUNS=all|name,name"
	@echo "spike-fake    M0 dry run with weight-free stand-in models (checks the plumbing)"
	@echo "test          pytest (incl. slow tests that build random-weight models)"
	@echo "test-fast     pytest without the slow tests"
	@echo "gpu-serve     run the SAM Audio HTTP service on this (CUDA) machine"
	@echo "modal-deploy  deploy the SAM Audio service to Modal"

setup:
	$(UV) sync $(EXTRAS)

fetch-models:
	$(UV) run python scripts/fetch_models.py

fetch-sam:
	$(UV) run python scripts/fetch_models.py --sam

spike:
	$(UV) run python spike/run_models.py --runs $(RUNS) $(SONGS)

spike-fake:
	$(UV) run python spike/run_models.py --fake --runs all $(SONGS)

test:
	$(UV) run pytest -q

test-fast:
	$(UV) run pytest -q -m "not slow"

lint:
	$(UV) run ruff check backend spike scripts eval

# On the GPU box, install the SAM stack first (see backend/gpu_service/README.md).
gpu-serve:
	uvicorn gpu_service.server:create_default_app --factory --app-dir backend --host 0.0.0.0 --port 8001

modal-deploy:
	cd backend && $(UV) run --with modal modal deploy -m gpu_service.modal_app
