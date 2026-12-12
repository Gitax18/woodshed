# Dev runs natively (Docker on macOS has no MPS access). The docker-* targets are for running it elsewhere.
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
ARGS ?=
SYSTEMS ?= all
FAKE_EVAL := eval/out/fake

.PHONY: docker-up docker-down helpdev dev-fake api worker frontend-setup frontend-build frontend-test e2e check setup fetch-models fetch-sam doctor separate spike spike-fake eval-prepare eval eval-report eval-fake test test-fast lint colab-notebook gpu-serve modal-deploy

help:
	@echo "dev           run the web app: API on 127.0.0.1:8000 (+ /api/docs) and the job worker"
	@echo "dev-fake      the same with weight-free stand-in models (no downloads or GPU)"
	@echo "api / worker  run only the API (auto-reload) / only the worker"
	@echo "frontend-setup  npm ci in frontend/ (Node 22+); then make dev also starts Vite on :5173"
	@echo "frontend-build  build frontend/dist (served by the API at :8000)"
	@echo "frontend-test   TypeScript check + Vitest;  e2e: Playwright smoke test (full stack, fake models)"
	@echo "check         lint + test + frontend-test"
	@echo "setup         install Python deps (torch, msst; mlx-audio on macOS)"
	@echo "fetch-models  download the guitar model into models/ and record SHA-256"
	@echo "(parked: fetch-sam, spike, eval*, colab-notebook, gpu-serve, modal-deploy; see DECISIONS D42)"
	@echo "fetch-sam     pre-download the gated SAM Audio checkpoint (needs HF access + HF_TOKEN)"
	@echo "doctor        check GPU, memory, packages, weights and HF token"
	@echo "separate      separate SONGS into results/ (ARGS='--mp3 --zip')"
	@echo "spike         M0: run every model on SONGS (default: spike/songs/*), RUNS=all|name,name"
	@echo "spike-fake    M0 dry run with weight-free stand-in models (checks the plumbing)"
	@echo "eval-prepare  M3: make an eval set: SOURCE=moisesdb|mine SRC=<folder> SET=eval/sets/<name> [ARGS='--limit 10 --excerpt 60']"
	@echo "eval          M3: score the pipeline on SET (resumable), SYSTEMS=all|local|sam|name,name -> eval/out/<set>/report.md"
	@echo "eval-report   M3: one report from several output folders: OUT='eval/out/a eval/out/b' [ARGS='--dest eval/out/all']"
	@echo "eval-fake     M3 dry run: synthetic stems + stand-in models (checks the plumbing)"
	@echo "test          pytest (incl. slow tests that build random-weight models)"
	@echo "test-fast     pytest without the slow tests"
	@echo "colab-notebook regenerate notebooks/colab.ipynb from scripts/make_colab_notebook.py"
	@echo "gpu-serve     run the SAM Audio HTTP service on this (CUDA) machine"
	@echo "modal-deploy  deploy the SAM Audio service to Modal"

setup:
	$(UV) sync $(EXTRAS)

docker-up:
	docker compose run --rm --build fetch-models
	docker compose up -d --build --wait
	@echo "App: http://127.0.0.1:$${GI_PORT:-8000}"

docker-down:
	docker compose down

dev:
	$(UV) run python scripts/dev.py

dev-fake:
	$(UV) run python scripts/dev.py --fake

api:
	$(UV) run uvicorn app.api:create_default_app --factory --app-dir backend --reload --reload-dir backend/app

worker:
	cd backend && $(UV) run python -m app.worker

frontend-setup:
	cd frontend && npm ci

frontend-build:
	cd frontend && npm run build

frontend-test:
	cd frontend && npm run typecheck && npm test

e2e: frontend-build
	cd frontend && npx playwright test

check: lint test frontend-test

fetch-models:
	$(UV) run python scripts/fetch_models.py

fetch-sam:
	$(UV) run python scripts/fetch_models.py --sam

doctor:
	$(UV) run python -m app.cli doctor

separate:
	$(UV) run python -m app.cli separate $(ARGS) $(SONGS)

spike:
	$(UV) run python spike/run_models.py --runs $(RUNS) $(SONGS)

spike-fake:
	$(UV) run python spike/run_models.py --fake --runs all $(SONGS)

eval-prepare:
	@test -n "$(SOURCE)" -a -n "$(SRC)" -a -n "$(SET)" || { echo "usage: make eval-prepare SOURCE=moisesdb|mine SRC=<folder> SET=eval/sets/<name>"; exit 2; }
	$(UV) run python -m app.evaluation prepare $(SOURCE) $(SRC) --out $(SET) $(ARGS)

eval:
	@test -n "$(SET)" || { echo "usage: make eval SET=eval/sets/<name> [SYSTEMS=all|local|sam|name,...] [ARGS=...]"; exit 2; }
	$(UV) run python -m app.evaluation run $(SET) --systems $(SYSTEMS) $(ARGS)

eval-report:
	@test -n "$(OUT)" || { echo "usage: make eval-report OUT='eval/out/a eval/out/b' [ARGS='--dest eval/out/all']"; exit 2; }
	$(UV) run python -m app.evaluation report $(OUT) $(ARGS)

eval-fake:
	rm -rf $(FAKE_EVAL)
	$(UV) run python -m app.evaluation synth $(FAKE_EVAL)/raw
	$(UV) run python -m app.evaluation prepare moisesdb $(FAKE_EVAL)/raw/moisesdb --out $(FAKE_EVAL)/sets/moisesdb --excerpt 6
	$(UV) run python -m app.evaluation prepare mine $(FAKE_EVAL)/raw/mine --out $(FAKE_EVAL)/sets/mine
	$(UV) run python -m app.evaluation run $(FAKE_EVAL)/sets/moisesdb --fake --systems local --out $(FAKE_EVAL)/moisesdb
	$(UV) run python -m app.evaluation run $(FAKE_EVAL)/sets/mine --fake --systems all --out $(FAKE_EVAL)/mine
	$(UV) run python -m app.evaluation report $(FAKE_EVAL)/moisesdb $(FAKE_EVAL)/mine --dest $(FAKE_EVAL)
	@echo "Report: $(FAKE_EVAL)/report.md"

test:
	$(UV) run pytest -q

test-fast:
	$(UV) run pytest -q -m "not slow"

lint:
	$(UV) run ruff check backend spike scripts eval

colab-notebook:
	$(UV) run python scripts/make_colab_notebook.py

# On the GPU box, install the SAM stack first (see backend/gpu_service/README.md).
gpu-serve:
	uvicorn gpu_service.server:create_default_app --factory --app-dir backend --host 0.0.0.0 --port 8001

modal-deploy:
	cd backend && $(UV) run --with modal modal deploy -m gpu_service.modal_app
