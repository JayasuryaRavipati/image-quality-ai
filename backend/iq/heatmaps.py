"""Per-issue localisation maps built from local feature responses.

They are not model saliency; they show *where* the interpretable statistic that drives each
issue is abnormal (e.g. where local sharpness is low), which is what a reviewer needs to
see to verify a decision. Maps are returned as float arrays in [0, 1] at tile resolution
and rendered to RGBA PNG overlays.
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import laplacian_variance_map, local_mean_map, local_std_map, noise_residual

# Matches the "reference" scale used by the explanations: clean images have tile Laplacian
# variance around a few hundred; below ~30 is visibly soft.
_LAP_SOFT = 30.0
_LAP_SHARP = 400.0


def _smooth(m: np.ndarray) -> np.ndarray:
    if m.shape[0] < 3 or m.shape[1] < 3:
        return m
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8)


def issue_maps(bgr: np.ndarray) -> dict[str, np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    lv = laplacian_variance_map(gray)
    mean = local_mean_map(gray)
    std = local_std_map(gray)
    residual = noise_residual(gray)
    res_std = local_std_map(residual)

    lv_log = np.log1p(lv)
    blur = 1.0 - (lv_log - np.log1p(_LAP_SOFT)) / (np.log1p(_LAP_SHARP) - np.log1p(_LAP_SOFT))
    blur = np.clip(blur, 0, 1)
    # flat regions (sky, walls) are not evidence of blur - damp tiles with no texture in the original
    blur *= np.clip(std / 8.0, 0.15, 1.0)

    under = np.clip((70.0 - mean) / 60.0, 0, 1)
    over = np.clip((mean - 190.0) / 55.0, 0, 1)
    noise = np.clip((res_std - 2.0) / 25.0, 0, 1)
    low_contrast = np.clip((18.0 - std) / 16.0, 0, 1)

    # corruption: flat blocks, abrupt tile-level discontinuities and blocky residual patches
    flat = (std < 1.0).astype(np.float64)
    gy = np.abs(np.diff(mean, axis=0, prepend=mean[:1]))
    gx = np.abs(np.diff(mean, axis=1, prepend=mean[:, :1]))
    jumps = np.clip((np.maximum(gx, gy) - 40.0) / 60.0, 0, 1)
    patchy = np.clip((res_std - np.median(res_std) * 3 - 4) / 20.0, 0, 1)
    corruption = np.clip(np.maximum.reduce([flat, jumps, patchy]), 0, 1)

    # defects: outlier pixels (spots, scratches, dead pixels) and locally anomalous tiles
    outlier = (np.abs(residual) > max(18.0, 6.0 * float(np.median(np.abs(residual)) * 1.4826 + 1.0))).astype(np.float64)
    outlier_tiles = local_std_map(outlier * 255.0) / 128.0
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tophat = np.maximum(cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, kernel), cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, kernel)).astype(np.float64)
    tophat_tiles = local_mean_map((tophat > 45).astype(np.float64))
    defect = np.clip(np.maximum(outlier_tiles, tophat_tiles * 4.0), 0, 1)

    return {
        "blur": _smooth(blur),
        "underexposure": _smooth(under),
        "overexposure": _smooth(over),
        "noise": _smooth(noise),
        "low_contrast": _smooth(low_contrast),
        "corruption": _smooth(corruption),
        "visual_defect": _smooth(defect),
    }


def render_overlay(map_: np.ndarray, size_wh: tuple[int, int], max_alpha: float = 0.55) -> np.ndarray:
    """Render a [0,1] map as an RGBA overlay (transparent -> amber -> red) at the given size."""
    w, h = size_wh
    m = cv2.resize(map_.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    m = np.clip(m, 0, 1)
    # colour ramp: yellow (low) -> red (high)
    r = np.full_like(m, 255.0)
    g = 200.0 * (1.0 - m) + 40.0 * m
    b = np.full_like(m, 20.0)
    a = (m ** 0.8) * max_alpha * 255.0
    rgba = np.stack([b, g, r, a], axis=-1).astype(np.uint8)  # BGRA for OpenCV PNG encoder
    return rgba


def encode_png(rgba: np.ndarray) -> bytes | None:
    ok, buf = cv2.imencode(".png", rgba)
    return buf.tobytes() if ok else None
