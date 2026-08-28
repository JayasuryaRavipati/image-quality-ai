.PHONY: help setup fetch-data dataset train backend frontend test test-backend test-frontend samples up down logs

PY := backend/.venv/bin/python

help:
	@echo "setup          create backend venv (uv) and install frontend deps"
	@echo "fetch-data     download the Kodak images and build data/clean"
	@echo "dataset        generate the synthetic feature dataset"
	@echo "train          train + evaluate the model (writes models/ and reports/)"
	@echo "samples        write demo images with different quality conditions to backend/data/samples"
	@echo "backend        run the API with auto-reload on :8000"
	@echo "frontend       run the Vite dev server on :5173"
	@echo "test           run backend + frontend tests"
	@echo "up / down      docker compose up --build / down"

setup:
	cd backend && uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
	cd frontend && npm install

fetch-data:
	mkdir -p backend/data/raw_kodak
	cd backend/data/raw_kodak && for i in $$(seq -w 1 24); do curl -sS -o kodim$$i.png https://r0k.us/graphics/kodak/kodak/kodim$$i.png; done
	cd backend && .venv/bin/python -m iq.prepare_data

dataset:
	cd backend && .venv/bin/python -m iq.dataset --samples-train 200 --samples-test 70 --workers 8

train:
	cd backend && OMP_NUM_THREADS=4 .venv/bin/python -m iq.train

samples:
	cd backend && .venv/bin/python -m iq.make_samples

backend:
	cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

test: test-backend test-frontend

test-backend:
	cd backend && .venv/bin/python -m pytest -q

test-frontend:
	cd frontend && npm test

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f
