"""Hybrid image-quality model: engineered features -> learned decision component.

Per issue type:
  * CalibratedClassifierCV(HistGradientBoostingClassifier), 5-fold, sigmoid calibration.
    The five fold-members are also used as a small ensemble: their disagreement (std of the
    predicted probability) is reported as an uncertainty estimate.
  * HistGradientBoostingRegressor predicting the degradation intensity in [0, 1] (severity),
    trained only on samples where the issue is present.
Overall:
  * HistGradientBoostingRegressor predicting the 0-100 quality score.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import ISSUE_TYPES
from .degradations import severity_from_intensity
from .features import FEATURE_NAMES, features_to_vector

LABEL_ACCEPTABLE = "ACCEPTABLE"
LABEL_DEGRADED = "DEGRADED"
LABEL_DEFECTIVE = "DEFECTIVE"
SCORE_BANDS = {"acceptable_min": 70.0, "degraded_min": 40.0}

ISSUE_DESCRIPTIONS = {
    "blur": "Insufficient sharpness (defocus, motion or resolution loss)",
    "underexposure": "Image is too dark; shadow detail is lost",
    "overexposure": "Image is too bright; highlights are clipped",
    "noise": "Sensor / compression noise reduces detail",
    "low_contrast": "Flat tonal range (haze, fog or washed-out rendering)",
    "corruption": "File or pixel-level corruption, heavy compression or decode damage",
    "visual_defect": "Localised defects: scratches, spots, dead pixels, occlusions or stains",
}

# Direction in which a feature moves when the issue is present (for plain-language explanations).
FEATURE_DIRECTION_HINTS = {
    "laplacian_var": "lower means softer edges",
    "laplacian_var_log": "lower means softer edges",
    "lap_tile_max_log": "lower means no sharp region anywhere",
    "lap_tile_p90_log": "lower means few sharp regions",
    "fft_hf_ratio": "lower means less fine detail",
    "tenengrad_log": "lower means weaker gradients",
    "reblur_ratio": "lower means blurring changes little",
    "edge_density": "lower means fewer edges",
    "brightness_mean": "average pixel intensity",
    "brightness_median": "median pixel intensity",
    "brightness_p5": "shadow level",
    "brightness_p95": "highlight level",
    "brightness_p99": "highlight level",
    "clip_low_frac": "share of pixels crushed to black",
    "clip_high_frac": "share of pixels clipped to white",
    "dark_frac": "share of dark pixels",
    "bright_frac": "share of bright pixels",
    "dark_tile_frac": "share of dark regions",
    "bright_tile_frac": "share of bright regions",
    "rms_contrast": "global contrast",
    "dynamic_range": "spread between shadows and highlights",
    "michelson_contrast": "normalised contrast",
    "local_contrast_mean": "average local contrast",
    "noise_sigma_immerkaer": "estimated noise standard deviation",
    "residual_std_flat": "noise measured in flat areas",
    "residual_mad_flat": "robust noise level in flat areas",
    "residual_std": "high-frequency residual energy",
    "noise_to_signal": "noise relative to image structure",
    "chroma_noise_std": "colour noise",
    "impulse_frac": "share of impulse (salt & pepper) pixels",
    "blockiness": "8x8 block boundary strength (JPEG)",
    "unique_levels_frac": "share of grey levels in use (banding when low)",
    "flat_block_frac": "share of perfectly flat blocks",
    "largest_flat_region_frac": "largest perfectly flat area",
    "flat_rect_count": "rectangular flat patches",
    "flat_rect_area_frac": "area covered by rectangular flat patches",
    "constant_row_frac": "share of constant rows",
    "row_jump_frac": "rows with abrupt discontinuities",
    "col_jump_frac": "columns with abrupt discontinuities",
    "residual_tile_ratio": "spread of local noise (patchy corruption when high)",
    "tile_anomaly_max": "strongest region that differs from its surroundings",
    "extreme_blob_count": "pure black/white blobs",
    "extreme_blob_area_frac": "area of pure black/white blobs",
    "extreme_line_count": "pure black/white lines",
    "thin_line_count": "long thin high-contrast lines",
    "spot_count": "compact high-contrast spots",
    "outlier_pixel_frac": "share of outlier pixels",
    "hist_entropy": "tonal richness",
    "hist_peak_frac": "dominance of a single grey level",
}


@dataclass
class IssuePrediction:
    type: str
    confidence: float
    uncertainty: float
    severity: str
    severity_score: float
    detected: bool
    description: str
    evidence: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class QualityPrediction:
    quality_score: float
    quality_label: str
    issues: list[IssuePrediction]
    candidates: list[IssuePrediction]
    score_uncertainty: float
    model_version: str


class QualityModel:
    def __init__(self) -> None:
        self.version = "0.0.0"
        self.trained_at = ""
        self.feature_names: list[str] = list(FEATURE_NAMES)
        self.classifiers: dict[str, CalibratedClassifierCV] = {}
        self.severity_regressors: dict[str, HistGradientBoostingRegressor] = {}
        self.score_regressor: HistGradientBoostingRegressor | None = None
        self.score_members: list[HistGradientBoostingRegressor] = []
        self.thresholds: dict[str, float] = {k: 0.5 for k in ISSUE_TYPES}
        self.clean_reference: dict[str, dict[str, float]] = {}
        self.feature_importance: dict[str, dict[str, float]] = {}
        self.feature_relevance: dict[str, dict[str, float]] = {}
        self.metrics: dict[str, Any] = {}
        self.training_info: dict[str, Any] = {}

    # ---------------------------------------------------------------- training
    @staticmethod
    def _make_classifier(seed: int) -> CalibratedClassifierCV:
        base = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=10,
            l2_regularization=0.5, random_state=seed,
        )
        return CalibratedClassifierCV(base, method="sigmoid", cv=5, ensemble=True)

    @staticmethod
    def _make_regressor(seed: int) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=10,
            l2_regularization=0.5, random_state=seed,
        )

    def fit(self, X: np.ndarray, intensities: np.ndarray, scores: np.ndarray, version: str, seed: int = 0) -> None:
        self.version = version
        self.trained_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for j, issue in enumerate(ISSUE_TYPES):
            y = (intensities[:, j] > 0).astype(int)
            clf = self._make_classifier(seed + j)
            clf.fit(X, y)
            self.classifiers[issue] = clf
            pos = intensities[:, j] > 0
            reg = self._make_regressor(seed + 100 + j)
            reg.fit(X[pos], intensities[pos, j])
            self.severity_regressors[issue] = reg
        self.score_regressor = self._make_regressor(seed + 500)
        self.score_regressor.fit(X, scores)
        rng = np.random.default_rng(seed)
        self.score_members = []
        for m in range(5):
            idx = rng.integers(0, len(X), len(X))
            member = self._make_regressor(seed + 600 + m)
            member.fit(X[idx], scores[idx])
            self.score_members.append(member)
        clean = intensities.sum(axis=1) == 0
        self.clean_reference = {
            name: {
                "p5": float(np.percentile(X[clean, i], 5)),
                "p50": float(np.percentile(X[clean, i], 50)),
                "p95": float(np.percentile(X[clean, i], 95)),
                "std": float(X[clean, i].std()),
            }
            for i, name in enumerate(self.feature_names)
        }

    # --------------------------------------------------------------- inference
    def _issue_probabilities(self, x: np.ndarray, issue: str) -> tuple[float, float]:
        clf = self.classifiers[issue]
        members = [c.predict_proba(x)[0, 1] for c in clf.calibrated_classifiers_]
        return float(np.mean(members)), float(np.std(members))

    def predict_from_vector(self, x: np.ndarray, features: dict[str, float] | None = None) -> QualityPrediction:
        x2 = x.reshape(1, -1)
        issues: list[IssuePrediction] = []
        candidates: list[IssuePrediction] = []
        for issue in ISSUE_TYPES:
            p, unc = self._issue_probabilities(x2, issue)
            thr = self.thresholds.get(issue, 0.5)
            detected = p >= thr
            sev_score = float(np.clip(self.severity_regressors[issue].predict(x2)[0], 0.0, 1.0))
            pred = IssuePrediction(
                type=issue,
                confidence=round(p, 4),
                uncertainty=round(unc, 4),
                severity=severity_from_intensity(sev_score),
                severity_score=round(sev_score, 4),
                detected=bool(detected),
                description=ISSUE_DESCRIPTIONS[issue],
                evidence=self.explain_issue(issue, x, features) if (detected or p >= 0.25) else [],
            )
            if detected:
                issues.append(pred)
            elif p >= 0.25:
                candidates.append(pred)
        issues.sort(key=lambda i: (-i.severity_score * i.confidence, -i.confidence))
        candidates.sort(key=lambda i: -i.confidence)

        score = float(np.clip(self.score_regressor.predict(x2)[0], 0.0, 100.0))
        member_scores = [float(m.predict(x2)[0]) for m in self.score_members]
        score_unc = float(np.std(member_scores)) if member_scores else 0.0
        label = self.label_for(score, issues)
        return QualityPrediction(
            quality_score=round(score, 1),
            quality_label=label,
            issues=issues,
            candidates=candidates,
            score_uncertainty=round(score_unc, 2),
            model_version=self.version,
        )

    def predict(self, features: dict[str, float]) -> QualityPrediction:
        return self.predict_from_vector(features_to_vector(features), features)

    @staticmethod
    def label_for(score: float, issues: list[IssuePrediction]) -> str:
        """Verdict from the score bands, kept consistent with the detected issues:
        a DEGRADED / DEFECTIVE verdict is always backed by at least one detected issue, and a
        confident high-severity corruption or defect is always DEFECTIVE."""
        severe_defect = any(
            i.type in ("corruption", "visual_defect") and i.severity == "high" and i.confidence >= 0.7
            for i in issues
        )
        if severe_defect:
            return LABEL_DEFECTIVE
        if not issues:
            return LABEL_ACCEPTABLE if score >= SCORE_BANDS["degraded_min"] else LABEL_DEGRADED
        if score < SCORE_BANDS["degraded_min"]:
            return LABEL_DEFECTIVE
        if score < SCORE_BANDS["acceptable_min"] or any(i.severity == "high" for i in issues):
            return LABEL_DEGRADED
        return LABEL_ACCEPTABLE

    # ----------------------------------------------------------- explainability
    def explain_issue(self, issue: str, x: np.ndarray, features: dict[str, float] | None, top_k: int = 4) -> list[dict[str, Any]]:
        """Local explanation. Features are weighted by a blend of permutation importance and the
        Spearman relevance of the feature to the issue intensity (robust to redundant features),
        then ranked by how far this image's value lies outside the clean reference range - so the
        listed evidence is what is actually abnormal in *this* image."""
        importance = self.feature_importance.get(issue, {})
        relevance = self.feature_relevance.get(issue, {})
        if not importance:
            return []
        max_imp = max(max(importance.values()), 1e-9)
        weights = {
            name: 0.5 * max(importance.get(name, 0.0), 0.0) / max_imp + 0.5 * relevance.get(name, 0.0)
            for name in self.feature_names
        }
        shortlist = sorted(weights, key=lambda n: -weights[n])[:10]
        candidates: list[tuple[float, dict[str, Any]]] = []
        for name in shortlist:
            weight = weights[name]
            ref = self.clean_reference.get(name)
            if not ref:
                continue
            idx = self.feature_names.index(name)
            value = float(x[idx])
            lo, mid, hi = ref["p5"], ref["p50"], ref["p95"]
            width = max(hi - lo, 2.0 * ref.get("std", 0.0), 0.05 * abs(mid), 1e-3)
            if value < lo:
                relation, deviation = "below", (lo - value) / width
            elif value > hi:
                relation, deviation = "above", (value - hi) / width
            else:
                relation, deviation = "within", 0.0
            rank = weight * (0.15 + min(deviation, 3.0))
            candidates.append((rank, {
                "feature": name,
                "value": round(value, 4),
                "clean_range": [round(lo, 4), round(hi, 4)],
                "clean_median": round(mid, 4),
                "relation": relation,
                "importance": round(float(importance.get(name, 0.0)), 4),
                "hint": FEATURE_DIRECTION_HINTS.get(name, ""),
            }))
        candidates.sort(key=lambda c: -c[0])
        return [c[1] for c in candidates[:top_k]]

    # ------------------------------------------------------------- persistence
    def save(self, path: str) -> None:
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: str) -> QualityModel:
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise TypeError("artifact is not a QualityModel")
        if model.feature_names != list(FEATURE_NAMES):
            raise ValueError("model artifact was trained with a different feature set; retrain the model")
        return model

    def card(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "trained_at": self.trained_at,
            "issue_types": list(ISSUE_TYPES),
            "n_features": len(self.feature_names),
            "thresholds": self.thresholds,
            "metrics": self.metrics,
            "feature_importance": self.feature_importance,
            "training": self.training_info,
            "score_bands": SCORE_BANDS,
        }
