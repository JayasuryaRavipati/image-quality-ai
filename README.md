# ImageQA – AI-Powered Image Quality & Defect Detection

A full-stack application that accepts an image and evaluates its visual quality: an overall
0–100 **quality score**, a label (**ACCEPTABLE / DEGRADED / DEFECTIVE**), the detected
issues (**blur, under-exposure, over-exposure, noise, low contrast, corruption, visual
defect**) with severity, calibrated confidence and uncertainty, interpretable image
statistics, plain-language explanations and per-issue localisation heatmaps.
Every analysis is persisted and browsable. No external AI/vision service is used; inference
runs on CPU inside the container.

| Layer | Technology |
|---|---|
| Computer vision | OpenCV + NumPy: 74 engineered quality statistics (`backend/iq/features.py`) |
| AI decision component | scikit-learn: per-issue calibrated gradient-boosting ensembles, severity regressors, quality-score regressor, trained on synthetic degradations (`backend/iq/model.py`, `train.py`) |
| Backend | FastAPI, SQLAlchemy (SQLite by default, PostgreSQL via env var), Pydantic |
| Frontend | React 19 + TypeScript + Vite, plain CSS, React Router |
| Deployment | Docker Compose (backend + nginx-served frontend), GitHub Actions CI |

## Requirement coverage

| Assessment section | Where it is met |
|---|---|
| 1. Problem statement: image in, quality verdict out (acceptable / degraded / potentially defective) | `POST /api/v1/analyses` returns `quality_score`, `quality_label` (ACCEPTABLE / DEGRADED / DEFECTIVE) and issues; UI "Analyse" page |
| 2. Detection: blur, under-exposure, over-exposure, noise, corruption, visual defect (+ low contrast, justified in `docs/MODEL.md`) | `backend/iq/model.py` (7 per-issue classifiers), `backend/iq/features.py` |
| 3. AI decision component (hybrid: engineered features + learned model), model selection, data preparation, training, evaluation explained | `docs/MODEL.md` sections 1, 3, 4, 5; `backend/iq/train.py` |
| 4. Image analysis: sharpness, brightness/exposure, contrast, noise, texture, saturation | 74 statistics in `backend/iq/features.py`; 16 shown in the UI with clean ranges |
| 5. Backend: REST upload/analyse, validation of invalid/unreadable files, JSON result, SQLite persistence, history endpoint, error handling and status codes | `backend/app/routes/analyses.py` (201/400/404/413/415/422/503), `backend/app/models.py`, `docs/API.md` |
| 6. Frontend: upload and start analysis, show image and assessment, score and issues, severity/confidence/statistics, history, loading/success/error states, responsive | `frontend/src/pages/AnalyzePage.tsx`, `HistoryPage.tsx`, `AnalysisDetailPage.tsx`; responsive layout in `index.css` |
| 7. Expected result format (score, label, issues with type/severity/confidence) | Superset returned by the API, see `docs/API.md` |
| 8. Dataset and training: synthetic degradations from clean images, how data were generated, evaluation on unseen images with evidence of generalisation | `backend/iq/degradations.py`, `backend/iq/dataset.py` (split by source image), out-of-domain test set; `docs/MODEL.md` section 4 |
| 9. Evaluation: precision/recall/F1/ROC-AUC/confusion matrix/regression error, failure cases, limitations, uncertain predictions | `backend/reports/EVALUATION.md`, `metrics.json`, Model page; `docs/MODEL.md` section 7 |
| 10. Explainability: interpretable statistics, feature importance, confidence, heatmaps | Per-issue evidence ("Why?"), statistics vs clean ranges, permutation importance on the Model page, per-issue heatmap overlays |
| 11. Deployment: runnable elsewhere, setup instructions, Docker, frontend/backend communication, env vars, health endpoint, documented model loading/inference | `docker-compose.yml`, Dockerfiles, nginx proxy, `.env.example`, `GET /api/v1/health`, README "How the model is loaded" |
| 12. Submission: source, README (setup/model/API/deployment), DB setup, API docs, evaluation results, sample images, Docker config | This README, `docs/`, `backend/reports/`, `backend/data/samples/`, `docker-compose.yml` |
| 13. Bonus: batch analysis, heatmaps, confidence calibration/uncertainty, model versioning, tests, concurrency, CI/CD, logging | `POST /analyses/batch`, heatmap endpoints, calibrated ensembles + score ±, `model_version` everywhere, pytest + vitest, bounded inference pool, `.github/workflows/ci.yml`, request/inference logs |

## Setup guide

### Prerequisites

| Option | Needs |
|---|---|
| A. Docker (recommended, ~5 min) | Docker Desktop 4.x or Docker Engine 24+ with Compose v2 (`docker compose version`) |
| B. Local development | Python 3.11 or 3.12, Node.js 20+, `npm`; optionally `uv` and `make` |

The trained model artifact is committed (`backend/models/quality_model.joblib`), so no training,
dataset download, GPU, API key or internet access is needed to run the application.

### A. Run with Docker Compose

```bash
git clone <this repo> && cd image-quality-ai
cp .env.example .env            # optional: ports and settings, defaults work as-is
docker compose up --build -d    # builds backend (~2-3 min first time) and frontend images
```

Verify:

```bash
docker compose ps                                   # both containers "healthy"
curl -s localhost:8000/api/v1/health                # {"status":"ok","model_loaded":true,...}
open http://localhost:8080                          # web UI (Windows: start http://localhost:8080)
```

* Web UI: <http://localhost:8080> · API docs (Swagger): <http://localhost:8000/docs> (also <http://localhost:8080/docs>)
* Try it with the bundled samples in `backend/data/samples/` (clean, blur, exposure, noise, low
  contrast, block corruption, JPEG q=5, scratches, occlusion, blur+noise, truncated file).
* Logs: `docker compose logs -f backend` · stop: `docker compose down` · wipe stored analyses: `docker compose down -v`

The frontend container (nginx) proxies `/api/*` to the backend container over the Compose
network, so no build-time API URL is required. Analyses, uploads, previews and heatmaps are
stored in the named volume `backend-data`.

### B. Run locally (development)

Backend:

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                # or: uv pip install -e ".[dev]"
uvicorn app.main:app --reload --port 8000
```

Frontend (second terminal):

```bash
cd frontend
npm install
npm run dev                                            # http://localhost:5173, proxies /api to :8000
```

Verify: `curl localhost:8000/api/v1/health` reports `"model_loaded": true`, and the sidebar in the
UI shows "API online". With `make` installed the same steps are `make setup`, `make backend`,
`make frontend`, `make test`.

Run the tests:

```bash
cd backend && pytest -q          # 23 tests: features, degradations, decoding, API
cd frontend && npm test          # vitest component tests
```

### Troubleshooting

| Symptom | Fix |
|---|---|
| `Cannot connect to the Docker daemon` | Start Docker Desktop / `sudo systemctl start docker` |
| Port 8080 or 8000 already in use | Set `FRONTEND_PORT` / `BACKEND_PORT` in `.env` and re-run `docker compose up -d` |
| Health returns `"model_loaded": false` | The artifact at `IQ_MODEL_PATH` is missing or was trained with a different feature set; run `make train` (see Retraining) |
| UI shows "API unreachable" in local dev | Backend not running on :8000, or `VITE_PROXY_TARGET` points elsewhere |
| 413 on upload | Raise `IQ_MAX_UPLOAD_MB` (default 20) |
| Slow first request | scikit-learn/OpenCV warm-up; subsequent analyses take ~100-250 ms |

## How it works

```
upload ──► validate & decode (Pillow) ──► resize (≤768px) ──► 74 CV statistics ──┐
                                                                                  ▼
   SQLite ◄── persist result + files ◄── heatmaps + explanations ◄── learned models:
                                                                    7 × calibrated classifier (issue present?)
                                                                    7 × severity regressor
                                                                    1 × quality-score regressor (+ bootstrap ±)
```

1. **Validation** – content-type and magic-byte checks, size limit, resolution limit,
   graceful handling of undecodable bytes (HTTP 422) and *truncated* files (analysed, flagged
   as corruption, labelled DEFECTIVE).
2. **Image analysis** – sharpness (Laplacian variance, Tenengrad, FFT high-frequency ratio,
   per-tile sharpness), exposure (percentiles, clipping, dark/bright regions, entropy),
   contrast (RMS, dynamic range, local contrast), noise (Immerkær estimator, median residual in
   flat regions, chroma noise, impulse fraction), colour (saturation, colourfulness, Lab means),
   corruption cues (JPEG blockiness, flat/rectangular blocks, constant rows, row/column jumps,
   posterisation) and defect cues (black/white blobs and lines, top-hat spots, Hough thin
   lines, mid-scale blob anomalies). Details in [`docs/MODEL.md`](docs/MODEL.md).
3. **AI decision** – one `CalibratedClassifierCV(HistGradientBoosting)` per issue
   (5 fold-models → calibrated confidence + disagreement as uncertainty), a severity regressor
   per issue, a score regressor, thresholds tuned on out-of-fold predictions, and a small rule
   layer for the final label.
4. **Explainability** – per issue: the top contributing features (permutation importance)
   with the image's value versus the clean-image reference range; per image: statistics
   with clean ranges, confidence/uncertainty, score ±, and localisation heatmaps.

## Model, data and evaluation

* **Training data** – synthetic, controlled degradations (7 issue types, 25 sub-kinds,
  intensity 0.1–1.0, up to 3 co-occurring) applied to random multi-scale crops of 79 clean
  photographs (Kodak + USC-SIPI). 14 scikit-image photographs are a second, out-of-domain test.
* **Unseen-image evaluation** – splits are by *source image*: 6 Kodak + 14 USC-SIPI images
  (1,140 degraded views) are never used for training or threshold tuning.
* **Metrics** – per-issue precision / recall / F1 / ROC-AUC / AP / Brier / ECE, recall by
  severity and by sub-kind, severity MAE, exact-match ratio, score MAE/RMSE/r, 3-way label
  accuracy + confusion matrix. Full tables: [`backend/reports/EVALUATION.md`](backend/reports/EVALUATION.md);
  machine-readable: `backend/reports/metrics.json`; live in the app under **Model**.

<!-- METRICS:START -->
### Results (model 1.0.0)

| Test set | samples | macro F1 | macro ROC-AUC | exact match (7 flags) | score MAE | label accuracy |
|---|---|---|---|---|---|---|
| Held-out Kodak + USC-SIPI images (unseen) | 1140 | 0.861 | 0.968 | 0.746 | 11.4 | 0.759 |
| scikit-image photos (unseen, out-of-domain) | 840 | 0.761 | 0.942 | 0.518 | 19.1 | 0.598 |

Per issue on the held-out set:

| issue | precision | recall | F1 | ROC-AUC | ECE | recall low / med / high |
|---|---|---|---|---|---|---|
| blur | 0.957 | 0.838 | 0.893 | 0.990 | 0.016 | 0.74 / 0.87 / 0.88 |
| underexposure | 0.891 | 0.913 | 0.902 | 0.992 | 0.026 | 0.68 / 0.97 / 0.98 |
| overexposure | 0.983 | 0.869 | 0.922 | 0.997 | 0.012 | 0.69 / 0.97 / 0.98 |
| noise | 0.989 | 0.969 | 0.979 | 1.000 | 0.006 | 0.92 / 0.99 / 1.00 |
| low_contrast | 0.822 | 0.786 | 0.804 | 0.955 | 0.024 | 0.43 / 0.86 / 0.97 |
| corruption | 0.989 | 0.871 | 0.926 | 0.992 | 0.013 | 0.84 / 0.86 / 0.91 |
| visual_defect | 0.648 | 0.554 | 0.598 | 0.850 | 0.031 | 0.35 / 0.60 / 0.70 |
<!-- METRICS:END -->

Failure cases, uncertain predictions and limitations are discussed in
[`docs/MODEL.md`](docs/MODEL.md#7-known-failure-modes-and-limitations) and listed per test set in
`backend/reports/EVALUATION.md`.

### Retraining

```bash
make fetch-data     # downloads Kodak (r0k.us) + USC-SIPI, exports scikit-image photos → backend/data/clean
make dataset        # → backend/data/dataset.json  (~40 s, 8 workers)
make train          # → backend/models/quality_model.joblib, model_card.json, backend/reports/
make samples        # regenerate the demo images in backend/data/samples
```

`backend/data/clean` is committed (≈19 MB) so `make dataset && make train` work offline.
Set `--version` on `python -m iq.train` to bump the model version; it is embedded in the
artifact, reported by `/api/v1/health` and `/api/v1/model`, and stored with every analysis.

### How the model is loaded and inference is performed after deployment

At startup (`app/main.py` lifespan) the backend creates the database tables and loads the
joblib artifact from `IQ_MODEL_PATH` (baked into the image at `/app/models/quality_model.joblib`)
into a process-wide `ModelRegistry`. `QualityModel.load` verifies that the artifact's feature
list matches the running feature extractor and refuses to start with a mismatched model.
Each request decodes the image, extracts the feature vector and calls the model inside a bounded
`ThreadPoolExecutor` (`IQ_INFERENCE_WORKERS`, default 2), so simultaneous uploads queue instead
of oversubscribing the CPU; the whole path takes ~100–250 ms per image on a laptop core.
`GET /api/v1/health` reports `model_loaded` and `model_version`.

## API

See [`docs/API.md`](docs/API.md) for every endpoint, error code and example request, or open
`/docs` for the interactive OpenAPI UI. Minimal example:

```bash
curl -s -F "file=@backend/data/samples/02_blur_high.jpg" localhost:8000/api/v1/analyses | jq '{quality_score, quality_label, issues: [.issues[] | {type, severity, confidence}]}'
```

```json
{
  "quality_score": 31.6,
  "quality_label": "DEFECTIVE",
  "issues": [{"type": "blur", "severity": "high", "confidence": 0.98}]
}
```

## Database

* Default: SQLite file `backend/data/app.db` (in Docker: `/app/data/app.db` on the
  `backend-data` volume). Tables are created automatically at startup (`Base.metadata.create_all`).
* PostgreSQL: `pip install "psycopg[binary]"` (add it to `pyproject.toml` dependencies for Docker)
  and set `IQ_DATABASE_URL=postgresql+psycopg://user:password@host:5432/imageqa`. No other change
  is needed – the schema uses portable column types (JSON columns for issues/statistics/features).
* Schema: one table `analyses` (id, timestamps, file metadata, score, label, issues, candidates,
  statistics, raw feature vector, heatmap list, model version, processing time, warnings,
  storage directory). Files are stored on disk under `IQ_UPLOAD_DIR/<analysis id>/`.

## Configuration

All settings are environment variables with the `IQ_` prefix (see `.env.example` and
`backend/app/config.py`): database URL, upload directory, model path, upload size limit, batch
size, CORS origins, inference worker count, log level. Ports are set with `FRONTEND_PORT` /
`BACKEND_PORT` for Compose.

## Tests & CI

* Backend: `pytest` – feature extraction invariants, degradations, image decoding
  (garbage, truncated, formats), and API tests through FastAPI's `TestClient` against an
  isolated SQLite DB (upload, batch, validation errors 400/413/415/422, history, filters, delete, heatmaps).
* Frontend: `vitest` + Testing Library component tests; `tsc` type-check on build; oxlint.
* `.github/workflows/ci.yml` runs ruff + pytest, lint + tests + build for the frontend, then
  builds the Compose stack and checks the health endpoints.

## Bonus features implemented

Batch analysis (API + UI queue) · localisation heatmaps · calibrated confidence with ensemble
uncertainty and score ± · model versioning (artifact + API + stored results) · automated
backend/frontend tests · bounded inference pool for simultaneous requests · CI workflow ·
structured request/inference logging and health endpoint.

## Project layout

```
backend/
  app/            FastAPI application (config, database, models, schemas, routes, services)
  iq/             CV + ML package: features, degradations, dataset, train, model, heatmaps, imageio
  models/         trained artifact + model card
  reports/        evaluation report (EVALUATION.md, metrics.json)
  data/clean/     clean source images (Kodak, USC-SIPI, scikit-image)
  data/samples/   demo images with different quality conditions
  tests/
frontend/         React + TypeScript UI (nginx in Docker)
docs/             API.md, MODEL.md
docker-compose.yml, Makefile, .env.example, .github/workflows/ci.yml
```

## Credits

Clean images: Kodak Lossless True Color Image Suite; USC-SIPI Image Database (misc & aerials
volumes); scikit-image sample data. All other code and the model are original to this project.
