# Dev runs natively (Docker on macOS has no MPS access). The docker-* targets are for running it elsewhere.
SHELL := /bin/bash
UV ?= uv
# Let unsupported MPS ops fall back to CPU instead of crashing.
export PYTORCH_ENABLE_MPS_FALLBACK := 1

SONGS ?=
ARGS ?=

.PHONY: help setup frontend-setup fetch-models doctor separate dev dev-fake api worker frontend-build frontend-test e2e check test test-fast lint docker-up docker-down

help:
	@echo "setup           install the Python dependencies (torch, msst)"
	@echo "frontend-setup  npm ci in frontend/ (Node 22+); then make dev also starts Vite on :5173"
	@echo "fetch-models    download the guitar model into models/ and record its SHA-256"
	@echo "dev             run the web app: API on 127.0.0.1:8000 (+ /api/docs) and the job worker"
	@echo "dev-fake        the same with a weight-free stand-in model (no download or GPU)"
	@echo "api / worker    run only the API (auto-reload) / only the worker"
	@echo "doctor          check GPU, memory, packages and weights"
	@echo "separate        separate SONGS='a.mp3 b.wav' into results/ (ARGS='--mp3 --zip')"
	@echo "frontend-build  build frontend/dist (served by the API at :8000)"
	@echo "frontend-test   TypeScript check + Vitest;  e2e: Playwright smoke test (full stack, stand-in model)"
	@echo "test            pytest (incl. slow tests that build random-weight models);  test-fast skips them"
	@echo "check           lint + test + frontend-test"
	@echo "docker-up / docker-down"

setup:
	$(UV) sync --extra models --extra chords --extra dev

frontend-setup:
	cd frontend && npm ci

fetch-models:
	$(UV) run python scripts/fetch_models.py

doctor:
	$(UV) run python -m app.cli doctor

separate:
	$(UV) run python -m app.cli separate $(ARGS) $(SONGS)

dev:
	$(UV) run python scripts/dev.py

dev-fake:
	$(UV) run python scripts/dev.py --fake

api:
	$(UV) run uvicorn app.api:create_default_app --factory --app-dir backend --reload --reload-dir backend/app

worker:
	cd backend && $(UV) run python -m app.worker

frontend-build:
	cd frontend && npm run build

frontend-test:
	cd frontend && npm run typecheck && npm test

e2e: frontend-build
	cd frontend && npx playwright test

check: lint test frontend-test

test:
	$(UV) run pytest -q

test-fast:
	$(UV) run pytest -q -m "not slow"

lint:
	$(UV) run ruff check backend scripts

docker-up:
	docker compose run --rm --build fetch-models
	docker compose up -d --build --wait
	@echo "App: http://127.0.0.1:$${GI_PORT:-8000}"

docker-down:
	docker compose down
