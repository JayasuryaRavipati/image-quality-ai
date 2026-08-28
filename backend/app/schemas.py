from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    feature: str
    value: float
    clean_range: list[float]
    clean_median: float
    relation: str
    importance: float
    hint: str = ""


class Issue(BaseModel):
    type: str
    severity: str
    confidence: float = Field(ge=0, le=1)
    uncertainty: float = Field(ge=0, le=1)
    severity_score: float = Field(ge=0, le=1)
    description: str
    evidence: list[Evidence] = []


class Statistic(BaseModel):
    key: str
    label: str
    value: float
    unit: str = ""
    clean_range: list[float] | None = None


class ImageInfo(BaseModel):
    filename: str
    content_type: str
    size_bytes: int
    width: int
    height: int
    format: str


class AnalysisResult(BaseModel):
    id: str
    created_at: datetime
    quality_score: float
    quality_label: str
    score_uncertainty: float
    issues: list[Issue]
    candidates: list[Issue]
    statistics: list[Statistic]
    image: ImageInfo
    heatmaps: list[str]
    model_version: str
    processing_ms: int
    warnings: list[str] = []
    image_url: str
    preview_url: str
    heatmap_url_template: str


class AnalysisSummary(BaseModel):
    id: str
    created_at: datetime
    filename: str
    width: int
    height: int
    quality_score: float
    quality_label: str
    issue_types: list[str]
    model_version: str
    preview_url: str


class AnalysisPage(BaseModel):
    items: list[AnalysisSummary]
    total: int
    limit: int
    offset: int


class BatchItem(BaseModel):
    filename: str
    ok: bool
    result: AnalysisResult | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    items: list[BatchItem]
    succeeded: int
    failed: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    database: str
    uptime_seconds: float
    analyses_count: int | None = None


class ErrorResponse(BaseModel):
    detail: str
    code: str = "error"


class ModelInfo(BaseModel):
    version: str
    trained_at: str
    issue_types: list[str]
    n_features: int
    thresholds: dict[str, float]
    metrics: dict[str, Any]
    feature_importance: dict[str, dict[str, float]]
    training: dict[str, Any]
    score_bands: dict[str, float]
    loaded_from: str
