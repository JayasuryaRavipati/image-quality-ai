"""Synthetic, parameterised image degradations used to generate labelled training data.

Each function maps (clean BGR uint8 image, intensity in [0, 1], rng) -> degraded image.
Intensity 0.1 is designed to be "just noticeable" and 1.0 "severe"; severity buckets are
derived from intensity (see SEVERITY_BOUNDS).
"""
from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from . import ISSUE_TYPES

SEVERITY_BOUNDS = {"low": (0.0, 0.35), "medium": (0.35, 0.7), "high": (0.7, 1.01)}


def severity_from_intensity(x: float) -> str:
    for name, (lo, hi) in SEVERITY_BOUNDS.items():
        if lo <= x < hi:
            return name
    return "high"


def _clip(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


class _KindRecorder:
    """Wraps a Generator so the sub-kind chosen by a degradation is recorded for evaluation."""

    def __init__(self, rng: np.random.Generator, sink: dict[str, str], issue: str) -> None:
        self.rng, self.sink, self.issue = rng, sink, issue

    def choice(self, a, **kw):
        out = self.rng.choice(a, **kw)
        if isinstance(a, list) and all(isinstance(x, str) for x in a) and self.issue not in self.sink:
            self.sink[self.issue] = str(out)
        return out

    def __getattr__(self, name):
        return getattr(self.rng, name)


# --- blur ---------------------------------------------------------------------------------
def apply_blur(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["gaussian", "motion", "defocus"], p=[0.5, 0.3, 0.2])
    if kind == "gaussian":
        sigma = 0.9 + 7.0 * t
        return cv2.GaussianBlur(img, (0, 0), sigma)
    if kind == "motion":
        k = int(3 + 30 * t) | 1
        kernel = np.zeros((k, k), np.float64)
        kernel[k // 2, :] = 1.0
        angle = rng.uniform(0, 180)
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        kernel /= kernel.sum() + 1e-9
        return cv2.filter2D(img, -1, kernel)
    r = int(1 + 10 * t)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)).astype(np.float64)
    kernel /= kernel.sum()
    return cv2.filter2D(img, -1, kernel)


# --- exposure -----------------------------------------------------------------------------
def apply_underexposure(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float64) / 255.0
    gamma = 1.0 + 2.5 * t
    gain = 1.0 - 0.75 * t
    return _clip(255.0 * gain * np.power(x, gamma))


def apply_overexposure(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float64) / 255.0
    gamma = 1.0 / (1.0 + 2.0 * t)
    gain = 1.0 + 1.4 * t
    offset = 0.35 * t
    return _clip(255.0 * (gain * np.power(x, gamma) + offset))


# --- noise --------------------------------------------------------------------------------
def apply_noise(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["gaussian", "gaussian_color", "salt_pepper", "poisson"], p=[0.4, 0.2, 0.2, 0.2])
    x = img.astype(np.float64)
    if kind == "gaussian":
        sigma = 4.0 + 50.0 * t
        n = rng.normal(0, sigma, img.shape[:2])
        return _clip(x + n[:, :, None])
    if kind == "gaussian_color":
        sigma = 4.0 + 50.0 * t
        return _clip(x + rng.normal(0, sigma, img.shape))
    if kind == "salt_pepper":
        p = 0.004 + 0.12 * t
        out = img.copy()
        m = rng.random(img.shape[:2])
        out[m < p / 2] = 0
        out[m > 1 - p / 2] = 255
        return out
    scale = 30.0 - 27.0 * t
    return _clip(rng.poisson(x / 255.0 * scale) / scale * 255.0)


# --- contrast -----------------------------------------------------------------------------
def apply_low_contrast(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    x = img.astype(np.float64)
    mean = x.mean()
    factor = 1.0 - 0.85 * t
    haze = rng.uniform(0, 1) < 0.4
    out = mean + (x - mean) * factor
    if haze:
        out = out * (1 - 0.5 * t) + 200.0 * 0.5 * t
    return _clip(out)


# --- corruption ---------------------------------------------------------------------------
def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img


def apply_corruption(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["jpeg", "blocks", "partial_decode", "row_shift", "posterize"], p=[0.3, 0.25, 0.15, 0.15, 0.15])
    h, w = img.shape[:2]
    out = img.copy()
    if kind == "jpeg":
        return _jpeg(img, int(round(22 - 19 * t)))
    if kind == "blocks":
        n_blocks = int(2 + 30 * t)
        for _ in range(n_blocks):
            bh, bw = int(rng.integers(8, max(9, h // 5))), int(rng.integers(8, max(9, w // 5)))
            y, x = int(rng.integers(0, max(1, h - bh))), int(rng.integers(0, max(1, w - bw)))
            fill = rng.choice(["gray", "black", "noise", "shifted"])
            if fill == "gray":
                out[y:y + bh, x:x + bw] = 128
            elif fill == "black":
                out[y:y + bh, x:x + bw] = 0
            elif fill == "noise":
                out[y:y + bh, x:x + bw] = rng.integers(0, 256, (bh, bw, 3), dtype=np.uint8)
            else:
                sy, sx = int(rng.integers(0, max(1, h - bh))), int(rng.integers(0, max(1, w - bw)))
                out[y:y + bh, x:x + bw] = img[sy:sy + bh, sx:sx + bw]
        return out
    if kind == "partial_decode":
        cut = int(h * (1.0 - (0.08 + 0.6 * t)))
        out[cut:] = int(rng.choice([128, 0, 255]))
        return out
    if kind == "row_shift":
        n_bands = int(1 + 8 * t)
        for _ in range(n_bands):
            band = int(rng.integers(4, max(5, int(8 + 40 * t))))
            y = int(rng.integers(0, max(1, h - band)))
            shift = int(rng.integers(int(10 + 80 * t), int(20 + 200 * t)))
            out[y:y + band] = np.roll(out[y:y + band], shift, axis=1)
            if rng.random() < 0.5:
                out[y:y + band] = out[y:y + band][:, :, ::-1]
        return out
    levels = int(round(24 - 21 * t))
    q = 256 / levels
    return _clip(np.floor(img / q) * q + q / 2)


# --- visual defects -----------------------------------------------------------------------
def apply_visual_defect(img: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
    kind = rng.choice(["scratches", "spots", "dead_pixels", "occlusion", "stain"], p=[0.25, 0.25, 0.15, 0.2, 0.15])
    h, w = img.shape[:2]
    out = img.copy()
    if kind == "scratches":
        n = int(1 + 6 * t)
        for _ in range(n):
            color = int(rng.choice([0, 255, 235, 20]))
            thickness = int(rng.integers(1, 2 + int(3 * t)))
            x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
            length = int((0.3 + 0.7 * t) * max(h, w))
            angle = rng.uniform(0, np.pi)
            x1, y1 = int(x0 + length * np.cos(angle)), int(y0 + length * np.sin(angle))
            cv2.line(out, (x0, y0), (x1, y1), (color, color, color), thickness, cv2.LINE_AA)
        return out
    if kind == "spots":
        n = int(5 + 40 * t)
        for _ in range(n):
            r = int(rng.integers(3, 5 + int(12 * t)))
            c = int(rng.choice([0, 255, 30, 225]))
            cv2.circle(out, (int(rng.integers(0, w)), int(rng.integers(0, h))), r, (c, c, c), -1, cv2.LINE_AA)
        return out
    if kind == "dead_pixels":
        n = int(12 + 90 * t)
        for _ in range(n):
            y, x = int(rng.integers(0, h - 4)), int(rng.integers(0, w - 4))
            s = int(rng.integers(2, 4 + int(3 * t)))
            out[y:y + s, x:x + s] = rng.choice([[0, 0, 0], [255, 255, 255], [0, 0, 255], [0, 255, 0]])
        return out
    if kind == "occlusion":
        area = (0.02 + 0.3 * t) * h * w
        bw = int(min(w - 1, np.sqrt(area * rng.uniform(0.5, 2.0))))
        bh = int(min(h - 1, area / max(bw, 1)))
        y, x = int(rng.integers(0, max(1, h - bh))), int(rng.integers(0, max(1, w - bw)))
        color = rng.integers(0, 256, 3).tolist()
        out[y:y + bh, x:x + bw] = color
        return out
    n = int(1 + 5 * t)
    mask = np.zeros((h, w), np.float64)
    for _ in range(n):
        r = int(0.04 * min(h, w) + 0.18 * min(h, w) * t)
        blob = np.zeros((h, w), np.float64)
        axes = (r, max(2, int(r * rng.uniform(0.4, 1.0))))
        cv2.ellipse(blob, (int(rng.integers(0, w)), int(rng.integers(0, h))), axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        mask = np.maximum(mask, cv2.GaussianBlur(blob, (0, 0), max(1.0, r / 6)))
    dark = rng.random() < 0.7
    target = 8.0 if dark else 250.0
    alpha = (0.65 + 0.35 * t) * mask[:, :, None]
    return _clip(out.astype(np.float64) * (1 - alpha) + target * alpha)


DEGRADATIONS: dict[str, Callable[[np.ndarray, float, np.random.Generator], np.ndarray]] = {
    "blur": apply_blur,
    "underexposure": apply_underexposure,
    "overexposure": apply_overexposure,
    "noise": apply_noise,
    "low_contrast": apply_low_contrast,
    "corruption": apply_corruption,
    "visual_defect": apply_visual_defect,
}
assert set(DEGRADATIONS) == set(ISSUE_TYPES)

# Order of application (an in-camera pipeline: optics -> exposure -> sensor noise -> storage).
APPLY_ORDER = ["blur", "visual_defect", "underexposure", "overexposure", "low_contrast", "noise", "corruption"]
MUTUALLY_EXCLUSIVE = [("underexposure", "overexposure"), ("overexposure", "low_contrast")]


def sample_degradation_plan(rng: np.random.Generator, max_issues: int = 3) -> dict[str, float]:
    k = int(rng.choice([0, 1, 2, 3], p=[0.28, 0.44, 0.2, 0.08]))
    k = min(k, max_issues)
    plan: dict[str, float] = {}
    candidates = list(ISSUE_TYPES)
    rng.shuffle(candidates)
    for issue in candidates:
        if len(plan) >= k:
            break
        if any((issue == a and b in plan) or (issue == b and a in plan) for a, b in MUTUALLY_EXCLUSIVE):
            continue
        plan[issue] = float(rng.uniform(0.1, 1.0))
    return plan


def apply_plan(img: np.ndarray, plan: dict[str, float], rng: np.random.Generator,
               kinds: dict[str, str] | None = None) -> np.ndarray:
    """Apply every degradation in `plan`; if `kinds` is given, the chosen sub-kind per issue is stored."""
    out = img
    for issue in APPLY_ORDER:
        if issue in plan:
            r = _KindRecorder(rng, kinds, issue) if kinds is not None else rng
            out = DEGRADATIONS[issue](out, plan[issue], r)  # type: ignore[arg-type]
            if kinds is not None:
                kinds.setdefault(issue, "default")
    return out


QUALITY_WEIGHTS = {
    "blur": 0.85,
    "underexposure": 0.8,
    "overexposure": 0.8,
    "noise": 0.75,
    "low_contrast": 0.55,
    "corruption": 0.9,
    "visual_defect": 0.75,
}


def quality_score_target(plan: dict[str, float]) -> float:
    """Ground-truth quality score for a degradation plan: 100 for clean, multiplicative penalties."""
    score = 100.0
    for issue, t in plan.items():
        score *= 1.0 - QUALITY_WEIGHTS[issue] * (t ** 0.8)
    return float(max(0.0, min(100.0, score)))
