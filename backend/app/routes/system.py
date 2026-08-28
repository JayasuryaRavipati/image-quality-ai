from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Analysis
from ..schemas import HealthResponse, ModelInfo
from ..services.analyzer import registry

router = APIRouter(prefix="/api/v1", tags=["system"])
STARTED_AT = time.time()


@router.get("/health", response_model=HealthResponse, summary="Liveness / readiness check")
def health(db: Session = Depends(get_db)) -> HealthResponse:
    db_status = "ok"
    count = None
    try:
        db.execute(text("SELECT 1"))
        count = db.execute(select(func.count(Analysis.id))).scalar_one()
    except Exception as exc:  # noqa: BLE001
        db_status = f"error: {exc}"
    loaded = registry.model is not None
    return HealthResponse(
        status="ok" if loaded and db_status == "ok" else "degraded",
        model_loaded=loaded,
        model_version=registry.model.version if loaded else None,
        database=db_status,
        uptime_seconds=round(time.time() - STARTED_AT, 1),
        analyses_count=count,
    )


@router.get("/model", response_model=ModelInfo, summary="Model card: version, metrics, feature importance")
def model_info() -> ModelInfo:
    if registry.model is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Model unavailable: {registry.error}")
    card = registry.model.card()
    return ModelInfo(**card, loaded_from=str(registry.path))
