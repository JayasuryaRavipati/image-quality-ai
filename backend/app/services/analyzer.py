"""Orchestrates one analysis: decode -> features -> model -> heatmaps -> persistence."""
from __future__ import annotations

import logging
import mimetypes
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from iq.features import DISPLAY_STATISTICS, extract_features
from iq.heatmaps import encode_png, issue_maps, render_overlay
from iq.imageio import DecodedImage, ImageDecodeError, decode_image
from iq.model import QualityModel

from ..config import settings
from ..models import Analysis
from .storage import AnalysisStorage

log = logging.getLogger("iq.analyzer")

ALLOWED_CONTENT_TYPES = {
    "image/jpeg", "image/png", "image/webp", "image/bmp", "image/tiff", "image/gif",
    "application/octet-stream",  # browsers/curl sometimes send this; format is validated from bytes
}
EXT_FOR_FORMAT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "TIFF": ".tif", "GIF": ".gif"}


class ModelNotLoaded(RuntimeError):
    pass


class ModelRegistry:
    """Loads the model artifact once; inference runs in a bounded thread pool so a burst of
    simultaneous uploads is queued instead of oversubscribing the CPU."""

    def __init__(self) -> None:
        self.model: QualityModel | None = None
        self.path: Path | None = None
        self.error: str | None = None
        self._lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=max(1, settings.inference_workers), thread_name_prefix="inference")

    def load(self, path: Path) -> None:
        with self._lock:
            try:
                self.model = QualityModel.load(str(path))
                self.path = path
                self.error = None
                log.info("model %s loaded from %s", self.model.version, path)
            except Exception as exc:  # noqa: BLE001
                self.model = None
                self.error = str(exc)
                log.error("failed to load model from %s: %s", path, exc)

    def require(self) -> QualityModel:
        if self.model is None:
            raise ModelNotLoaded(self.error or "model not loaded")
        return self.model


registry = ModelRegistry()


def _statistics(model: QualityModel, features: dict[str, float]) -> list[dict[str, Any]]:
    out = []
    for key, (label, unit) in DISPLAY_STATISTICS.items():
        if key not in features:
            continue
        ref = model.clean_reference.get(key)
        out.append({
            "key": key,
            "label": label,
            "value": round(float(features[key]), 4),
            "unit": unit,
            "clean_range": [round(ref["p5"], 4), round(ref["p95"], 4)] if ref else None,
        })
    return out


def run_inference(data: bytes) -> dict[str, Any]:
    """CPU-bound part, executed inside the inference thread pool."""
    model = registry.require()
    t0 = time.perf_counter()
    decoded: DecodedImage = decode_image(data)
    features = extract_features(decoded.bgr)
    prediction = model.predict(features)
    maps = issue_maps(decoded.bgr)
    heatmaps: dict[str, bytes] = {}
    h, w = decoded.bgr.shape[:2]
    for issue in [i.type for i in prediction.issues] + [c.type for c in prediction.candidates]:
        png = encode_png(render_overlay(maps[issue], (w, h)))
        if png:
            heatmaps[issue] = png
    warnings: list[str] = []
    if decoded.truncated:
        warnings.append("File was truncated; the readable part was analysed and flagged as corrupted.")
    elapsed = int((time.perf_counter() - t0) * 1000)
    return {
        "decoded": decoded,
        "features": features,
        "prediction": prediction,
        "heatmaps": heatmaps,
        "warnings": warnings,
        "processing_ms": elapsed,
    }


def analyze_and_store(db: Session, data: bytes, filename: str, content_type: str, storage: AnalysisStorage) -> Analysis:
    model = registry.require()
    result = registry.executor.submit(run_inference, data).result()
    decoded: DecodedImage = result["decoded"]
    prediction = result["prediction"]
    features = result["features"]

    issues = [asdict(i) for i in prediction.issues]
    candidates = [asdict(c) for c in prediction.candidates]
    if decoded.truncated:
        # a truncated file is corruption by definition; make sure it is reported even if the
        # readable pixels look fine
        if not any(i["type"] == "corruption" for i in issues):
            issues.insert(0, {
                "type": "corruption", "confidence": 0.99, "uncertainty": 0.0, "severity": "high",
                "severity_score": 1.0, "detected": True,
                "description": "File is truncated: the image data ends before the declared size",
                "evidence": [],
            })
        prediction.quality_label = "DEFECTIVE"
        prediction.quality_score = min(prediction.quality_score, 35.0)

    analysis = Analysis(
        filename=filename[:255] or "upload",
        content_type=content_type or mimetypes.guess_type(filename)[0] or "application/octet-stream",
        size_bytes=len(data),
        width=decoded.width,
        height=decoded.height,
        image_format=decoded.format,
        quality_score=float(prediction.quality_score),
        quality_label=prediction.quality_label,
        score_uncertainty=float(prediction.score_uncertainty),
        issues=issues,
        candidates=candidates,
        statistics=_statistics(model, features),
        features={k: round(float(v), 6) for k, v in features.items()},
        heatmaps=list(result["heatmaps"].keys()),
        model_version=prediction.model_version,
        processing_ms=result["processing_ms"],
        warnings=result["warnings"],
        storage_dir="",
    )
    db.add(analysis)
    db.flush()
    ext = EXT_FOR_FORMAT.get(decoded.format, ".bin")
    storage.save_original(analysis.id, data, ext)
    storage.save_preview(analysis.id, decoded.original_bgr)
    for issue, png in result["heatmaps"].items():
        storage.save_heatmap(analysis.id, issue, png)
    analysis.storage_dir = str(storage.root / analysis.id)
    db.commit()
    db.refresh(analysis)
    log.info("analysis %s: %s score=%.1f label=%s issues=%s in %dms", analysis.id, filename,
             analysis.quality_score, analysis.quality_label, [i["type"] for i in issues], analysis.processing_ms)
    return analysis


__all__ = ["ALLOWED_CONTENT_TYPES", "ImageDecodeError", "ModelNotLoaded", "analyze_and_store", "registry"]
