# REST API

Base URL: `http://localhost:8000` (direct) or `http://localhost:8080` (through the frontend's nginx proxy).
Interactive OpenAPI docs: `GET /docs` · raw schema: `GET /openapi.json`.

All responses are JSON unless noted. Errors use `{"detail": "...", "code": "..."}`.

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/api/v1/health` | Liveness/readiness: model loaded, DB reachable, uptime, analysis count | 200 |
| GET | `/api/v1/model` | Model card: version, thresholds, evaluation metrics, feature importance, training info | 200 |
| POST | `/api/v1/analyses` | Upload one image (`multipart/form-data`, field `file`) and analyse it | 201 |
| POST | `/api/v1/analyses/batch` | Upload up to 12 images (field `files`, repeated); per-file success or error | 207 |
| GET | `/api/v1/analyses` | List previous analyses, newest first (`limit`, `offset`, `label`, `issue`) | 200 |
| GET | `/api/v1/analyses/{id}` | Full stored result | 200 |
| DELETE | `/api/v1/analyses/{id}` | Delete result + stored files | 204 |
| GET | `/api/v1/analyses/{id}/image` | Original uploaded file | 200 |
| GET | `/api/v1/analyses/{id}/preview` | JPEG preview (≤ 1024 px) | 200 |
| GET | `/api/v1/analyses/{id}/thumbnail` | JPEG thumbnail (≤ 320 px) | 200 |
| GET | `/api/v1/analyses/{id}/heatmap/{issue}` | RGBA PNG localisation overlay for a detected/candidate issue | 200 |

## Error codes

| Status | When |
|---|---|
| 400 | Empty file; unknown `issue` filter; more than 12 files in a batch |
| 404 | Unknown analysis id / missing stored file |
| 413 | File larger than `IQ_MAX_UPLOAD_MB` (default 20 MB) |
| 415 | Content type is not an image type |
| 422 | Bytes are not a decodable image (or `file` field missing); invalid query parameter |
| 503 | Model artifact could not be loaded |
| 500 | Unexpected error (logged server-side) |

Truncated-but-decodable files are **not** rejected: they are analysed and flagged as `corruption` with a warning.

## Examples

```bash
# health
curl -s localhost:8000/api/v1/health | jq

# analyse one image
curl -s -F "file=@backend/data/samples/02_blur_high.jpg" localhost:8000/api/v1/analyses | jq

# batch
curl -s -F "files=@backend/data/samples/00_clean.jpg" -F "files=@backend/data/samples/05_noise_medium.jpg" \
     localhost:8000/api/v1/analyses/batch | jq '.items[] | {filename, ok, score: .result.quality_score, label: .result.quality_label}'

# history (only degraded images that have blur)
curl -s "localhost:8000/api/v1/analyses?limit=10&label=DEGRADED&issue=blur" | jq

# heatmap overlay for the blur issue
curl -s localhost:8000/api/v1/analyses/<id>/heatmap/blur -o blur_heatmap.png
```

## Analysis result

```jsonc
{
  "id": "5d0f0c0b0f3a4e0f8f2a1d9d8a4d7c21",
  "created_at": "2026-08-28T07:12:44.120Z",
  "quality_score": 38.4,               // 0-100, learned regressor
  "quality_label": "DEFECTIVE",        // ACCEPTABLE (>=70) | DEGRADED (>=40) | DEFECTIVE
  "score_uncertainty": 2.1,            // std-dev of a 5-member bootstrap ensemble of score regressors
  "issues": [                          // issues whose calibrated probability passed the tuned threshold
    {
      "type": "blur",
      "severity": "high",              // low (<0.35) | medium (<0.7) | high, from severity_score
      "severity_score": 0.86,          // predicted degradation intensity 0-1
      "confidence": 0.97,              // calibrated probability that the issue is present
      "uncertainty": 0.02,             // spread across the 5 calibrated fold-models
      "description": "Insufficient sharpness (defocus, motion or resolution loss)",
      "evidence": [                    // top contributing statistics vs. the clean-image reference range
        {"feature": "fft_hf_ratio", "value": 0.21, "clean_range": [0.52, 0.71], "clean_median": 0.62,
         "relation": "below", "importance": 0.19, "hint": "lower means less fine detail"}
      ]
    }
  ],
  "candidates": [],                    // probability >= 0.25 but below threshold ("possible")
  "statistics": [                      // interpretable image statistics with clean p5-p95 range
    {"key": "brightness_mean", "label": "Mean brightness", "value": 118.2, "unit": "0-255", "clean_range": [63.1, 171.4]}
  ],
  "image": {"filename": "photo.jpg", "content_type": "image/jpeg", "size_bytes": 234511, "width": 1600, "height": 1067, "format": "JPEG"},
  "heatmaps": ["blur"],                // issues with a localisation overlay available
  "heatmap_url_template": "/api/v1/analyses/<id>/heatmap/{issue}",
  "preview_url": "/api/v1/analyses/<id>/preview",
  "image_url": "/api/v1/analyses/<id>/image",
  "model_version": "1.0.0",
  "processing_ms": 143,
  "warnings": []
}
```

The minimal shape requested by the assessment (`quality_score`, `quality_label`, `issues[{type, severity, confidence}]`) is a strict subset of this object.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `IQ_DATABASE_URL` | `sqlite:///<backend>/data/app.db` | SQLAlchemy URL; PostgreSQL works with `postgresql+psycopg://…` (install `psycopg[binary]`) |
| `IQ_UPLOAD_DIR` | `<backend>/data/uploads` | Where originals, previews and heatmaps are stored |
| `IQ_MODEL_PATH` | `<backend>/models/quality_model.joblib` | Model artifact loaded at startup |
| `IQ_MAX_UPLOAD_MB` | `20` | Upload size limit |
| `IQ_MAX_BATCH_FILES` | `12` | Files per batch request |
| `IQ_CORS_ORIGINS` | `http://localhost:5173,…` | Comma-separated allowed origins |
| `IQ_INFERENCE_WORKERS` | `2` | Size of the CPU inference thread pool (bounds concurrent analyses) |
| `IQ_LOG_LEVEL` | `INFO` | Logging level |
