from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from iq import ISSUE_TYPES

from ..config import settings
from ..database import get_db
from ..models import Analysis
from ..schemas import (
    AnalysisPage,
    AnalysisResult,
    AnalysisSummary,
    BatchItem,
    BatchResponse,
    ErrorResponse,
)
from ..services.analyzer import (
    ALLOWED_CONTENT_TYPES,
    ImageDecodeError,
    ModelNotLoaded,
    analyze_and_store,
)
from ..services.storage import AnalysisStorage

log = logging.getLogger("iq.api")
router = APIRouter(prefix="/api/v1/analyses", tags=["analyses"])


def get_storage() -> AnalysisStorage:
    return AnalysisStorage()


def to_result(a: Analysis) -> AnalysisResult:
    base = f"/api/v1/analyses/{a.id}"
    return AnalysisResult(
        id=a.id,
        created_at=a.created_at,
        quality_score=a.quality_score,
        quality_label=a.quality_label,
        score_uncertainty=a.score_uncertainty,
        issues=a.issues,
        candidates=a.candidates,
        statistics=a.statistics,
        image={
            "filename": a.filename, "content_type": a.content_type, "size_bytes": a.size_bytes,
            "width": a.width, "height": a.height, "format": a.image_format,
        },
        heatmaps=a.heatmaps,
        model_version=a.model_version,
        processing_ms=a.processing_ms,
        warnings=a.warnings or [],
        image_url=f"{base}/image",
        preview_url=f"{base}/preview",
        heatmap_url_template=f"{base}/heatmap/{{issue}}",
    )


def to_summary(a: Analysis) -> AnalysisSummary:
    return AnalysisSummary(
        id=a.id, created_at=a.created_at, filename=a.filename, width=a.width, height=a.height,
        quality_score=a.quality_score, quality_label=a.quality_label,
        issue_types=[i["type"] for i in (a.issues or [])], model_version=a.model_version,
        preview_url=f"/api/v1/analyses/{a.id}/thumbnail",
    )


async def _read_upload(file: UploadFile) -> bytes:
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            f"Unsupported content type '{file.content_type}'. Upload a JPEG, PNG, WebP, BMP, TIFF or GIF image.")
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"File exceeds the {settings.max_upload_mb:g} MB upload limit.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty.")
    return data


def _analyze(db: Session, storage: AnalysisStorage, data: bytes, file: UploadFile) -> Analysis:
    try:
        return analyze_and_store(db, data, file.filename or "upload", file.content_type or "", storage)
    except ImageDecodeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Invalid or unreadable image: {exc}") from exc
    except ModelNotLoaded as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Model unavailable: {exc}") from exc


@router.post("", response_model=AnalysisResult, status_code=status.HTTP_201_CREATED,
             responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                        415: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
             summary="Upload one image and analyse its quality")
async def create_analysis(file: UploadFile = File(...), db: Session = Depends(get_db),
                          storage: AnalysisStorage = Depends(get_storage)) -> AnalysisResult:
    data = await _read_upload(file)
    return to_result(_analyze(db, storage, data, file))


@router.post("/batch", response_model=BatchResponse, status_code=status.HTTP_207_MULTI_STATUS,
             summary="Analyse several images in one request (per-file success/error)")
async def create_batch(files: list[UploadFile] = File(...), db: Session = Depends(get_db),
                       storage: AnalysisStorage = Depends(get_storage)) -> BatchResponse:
    if len(files) > settings.max_batch_files:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"At most {settings.max_batch_files} files per batch.")
    items: list[BatchItem] = []
    for file in files:
        name = file.filename or "upload"
        try:
            data = await _read_upload(file)
            items.append(BatchItem(filename=name, ok=True, result=to_result(_analyze(db, storage, data, file))))
        except HTTPException as exc:
            db.rollback()
            items.append(BatchItem(filename=name, ok=False, error=str(exc.detail)))
    ok = sum(1 for i in items if i.ok)
    return BatchResponse(items=items, succeeded=ok, failed=len(items) - ok)


@router.get("", response_model=AnalysisPage, summary="List previous analyses (newest first)")
def list_analyses(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                  label: str | None = Query(None, pattern="^(ACCEPTABLE|DEGRADED|DEFECTIVE)$"),
                  issue: str | None = Query(None), db: Session = Depends(get_db)) -> AnalysisPage:
    if issue is not None and issue not in ISSUE_TYPES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown issue type '{issue}'.")
    stmt = select(Analysis)
    if label:
        stmt = stmt.where(Analysis.quality_label == label)
    rows = db.execute(stmt.order_by(Analysis.created_at.desc())).scalars().all()
    if issue:
        rows = [r for r in rows if any(i["type"] == issue for i in (r.issues or []))]
    total = len(rows)
    page = rows[offset:offset + limit]
    return AnalysisPage(items=[to_summary(a) for a in page], total=total, limit=limit, offset=offset)


def _get_or_404(db: Session, analysis_id: str) -> Analysis:
    a = db.get(Analysis, analysis_id)
    if a is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Analysis not found.")
    return a


@router.get("/{analysis_id}", response_model=AnalysisResult, responses={404: {"model": ErrorResponse}})
def get_analysis(analysis_id: str, db: Session = Depends(get_db)) -> AnalysisResult:
    return to_result(_get_or_404(db, analysis_id))


@router.delete("/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response,
               responses={404: {"model": ErrorResponse}})
def delete_analysis(analysis_id: str, db: Session = Depends(get_db), storage: AnalysisStorage = Depends(get_storage)):
    a = _get_or_404(db, analysis_id)
    db.delete(a)
    db.commit()
    storage.delete(analysis_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _file_response(path, media_type: str) -> FileResponse:
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "public, max-age=86400"})


@router.get("/{analysis_id}/image", summary="Original uploaded file")
def get_image(analysis_id: str, db: Session = Depends(get_db), storage: AnalysisStorage = Depends(get_storage)):
    a = _get_or_404(db, analysis_id)
    path = storage.find(analysis_id, "original")
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Stored image not found.")
    return _file_response(path, a.content_type if a.content_type.startswith("image/") else "application/octet-stream")


@router.get("/{analysis_id}/preview", summary="JPEG preview (max 1024 px)")
def get_preview(analysis_id: str, db: Session = Depends(get_db), storage: AnalysisStorage = Depends(get_storage)):
    _get_or_404(db, analysis_id)
    path = storage.find(analysis_id, "preview.jpg")
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Preview not found.")
    return _file_response(path, "image/jpeg")


@router.get("/{analysis_id}/thumbnail", summary="JPEG thumbnail (max 320 px)")
def get_thumbnail(analysis_id: str, db: Session = Depends(get_db), storage: AnalysisStorage = Depends(get_storage)):
    _get_or_404(db, analysis_id)
    path = storage.find(analysis_id, "thumb.jpg")
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Thumbnail not found.")
    return _file_response(path, "image/jpeg")


@router.get("/{analysis_id}/heatmap/{issue}", summary="RGBA PNG localisation overlay for one issue")
def get_heatmap(analysis_id: str, issue: str, db: Session = Depends(get_db), storage: AnalysisStorage = Depends(get_storage)):
    a = _get_or_404(db, analysis_id)
    if issue not in ISSUE_TYPES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Unknown issue type '{issue}'.")
    if issue not in (a.heatmaps or []):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No heatmap was generated for this issue.")
    path = storage.find(analysis_id, f"heatmap_{issue}.png")
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Heatmap file not found.")
    return _file_response(path, "image/png")
