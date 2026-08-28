"""Engineered image-quality features.

Every feature is a scalar with an interpretable meaning; the learned model consumes the
vector, and the API exposes a human-readable subset as "image statistics".
Images are expected in BGR uint8 at analysis size (long side <= ANALYSIS_MAX_SIDE).
"""
from __future__ import annotations

import cv2
import numpy as np

EPS = 1e-6
TILE = 32


def _tile_stats(arr: np.ndarray, tile: int, fn) -> np.ndarray:
    h, w = arr.shape[:2]
    ny, nx = max(1, h // tile), max(1, w // tile)
    out = np.empty((ny, nx), dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            out[j, i] = fn(arr[j * tile:(j + 1) * tile, i * tile:(i + 1) * tile])
    return out


def laplacian_variance_map(gray: np.ndarray, tile: int = TILE) -> np.ndarray:
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return _tile_stats(lap, tile, lambda b: float(b.var()))


def local_mean_map(gray: np.ndarray, tile: int = TILE) -> np.ndarray:
    return _tile_stats(gray, tile, lambda b: float(b.mean()))


def local_std_map(gray: np.ndarray, tile: int = TILE) -> np.ndarray:
    return _tile_stats(gray, tile, lambda b: float(b.std()))


def noise_residual(gray: np.ndarray) -> np.ndarray:
    """High-frequency residual after a 3x3 median filter (isolates noise from structure)."""
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(g8, 3).astype(np.float64)
    return gray - med


def immerkaer_noise_sigma(gray: np.ndarray) -> float:
    """Fast noise variance estimation (Immerkaer, 1996)."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT)
    return float(np.sum(np.abs(conv)) * np.sqrt(np.pi / 2) / (6.0 * (w - 2) * (h - 2)))


def fft_high_frequency_ratio(gray: np.ndarray, radius_frac: float = 0.25) -> float:
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    f = np.fft.fftshift(np.fft.fft2(small - small.mean()))
    mag = np.abs(f)
    cy, cx = 128, 128
    yy, xx = np.ogrid[:256, :256]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    total = mag.sum() + EPS
    return float(mag[r > radius_frac * 128].sum() / total)


def blockiness(gray: np.ndarray, block: int = 8) -> float:
    """Ratio of intensity jumps at 8px block boundaries vs. inside blocks (JPEG artefact cue)."""
    h, w = gray.shape
    if h < 2 * block or w < 2 * block:
        return 0.0
    dh = np.abs(np.diff(gray, axis=1))
    dv = np.abs(np.diff(gray, axis=0))
    cols = np.arange(1, w - 1)
    rows = np.arange(1, h - 1)
    bh = dh[:, cols[cols % block == block - 1]].mean() if np.any(cols % block == block - 1) else 0.0
    ih = dh[:, cols[cols % block != block - 1]].mean() + EPS
    bv = dv[rows[rows % block == block - 1], :].mean() if np.any(rows % block == block - 1) else 0.0
    iv = dv[rows[rows % block != block - 1], :].mean() + EPS
    return float(0.5 * (bh / ih + bv / iv))


def colorfulness(bgr: np.ndarray) -> float:
    """Hasler & Suesstrunk colourfulness metric."""
    b, g, r = [c.astype(np.float64) for c in cv2.split(bgr)]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def spot_features(gray: np.ndarray, residual: np.ndarray, sigma: float) -> dict[str, float]:
    """Defect cues: impulse outliers in the median residual, and compact high-contrast blobs /
    elongated segments found with morphological top-hats (dust, dead-pixel clusters, scratches)."""
    total = gray.size
    thr = max(6.0 * sigma, 18.0)
    impulse = (np.abs(residual) > thr).astype(np.uint8)
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    white = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, kernel).astype(np.float64)
    black = cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, kernel).astype(np.float64)
    smooth_grad = cv2.GaussianBlur(np.abs(residual), (0, 0), 3.0)
    contrast_thr = max(45.0, 8.0 * sigma)
    mask = ((white > contrast_thr) | (black > contrast_thr)) & (smooth_grad < 12.0)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
        widths = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
        heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    else:
        areas = widths = heights = np.array([])
    bbox = widths * heights + 1.0
    fill = areas / bbox
    elong = np.maximum(widths, heights) / (np.minimum(widths, heights) + 1.0)
    spots = (areas >= 4) & (areas <= 600) & (fill > 0.35) & (elong < 3.0)
    lines = (areas >= 25) & (elong >= 5.0)
    return {
        "outlier_pixel_frac": float(impulse.sum() / total),
        "spot_count": float(spots.sum()),
        "spot_area_frac": float(areas[spots].sum() / total) if spots.any() else 0.0,
        "line_segment_count": float(lines.sum()),
        "line_pixel_frac": float(areas[lines].sum() / total) if lines.any() else 0.0,
        "largest_outlier_blob_frac": float(areas.max() / total) if areas.size else 0.0,
    }


def flat_region_features(gray: np.ndarray, std_map: np.ndarray) -> dict[str, float]:
    flat = (std_map < 1.0).astype(np.uint8)
    frac = float(flat.mean())
    largest = 0.0
    if flat.any():
        n, _, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
        if n > 1:
            largest = float(stats[1:, cv2.CC_STAT_AREA].max() / flat.size)
    return {"flat_block_frac": frac, "largest_flat_region_frac": largest}


def line_structure_features(gray: np.ndarray) -> dict[str, float]:
    """Straight, image-wide discontinuities: constant rows/cols (partial decode, dead lines) and
    rows/cols whose mean jumps sharply against the next one (band shifts, block corruption)."""
    row_std = gray.std(axis=1)
    col_std = gray.std(axis=0)
    row_jump = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    col_jump = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    return {
        "constant_row_frac": float((row_std < 0.5).mean()),
        "constant_col_frac": float((col_std < 0.5).mean()),
        "row_jump_frac": float((row_jump > 4.0 * np.median(row_jump) + 8.0).mean()),
        "col_jump_frac": float((col_jump > 4.0 * np.median(col_jump) + 8.0).mean()),
        "row_jump_max": float(row_jump.max()),
        "col_jump_max": float(col_jump.max()),
    }


def flat_rectangle_features(gray: np.ndarray) -> dict[str, float]:
    """Perfectly flat regions with rectangular footprints (solid blocks, occlusions, decode fill)."""
    g = gray.astype(np.float32)
    mean = cv2.blur(g, (5, 5))
    sq = cv2.blur(g * g, (5, 5))
    local_std = np.sqrt(np.maximum(sq - mean * mean, 0))
    flat = (local_std < 0.75).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    if n <= 1:
        return {"flat_rect_count": 0.0, "flat_rect_area_frac": 0.0}
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    bbox = (stats[1:, cv2.CC_STAT_WIDTH] * stats[1:, cv2.CC_STAT_HEIGHT]).astype(np.float64)
    rect = (areas >= 100) & (areas / bbox > 0.9) & (areas < 0.95 * gray.size)
    return {
        "flat_rect_count": float(rect.sum()),
        "flat_rect_area_frac": float(areas[rect].sum() / gray.size) if rect.any() else 0.0,
    }


def extreme_blob_features(gray: np.ndarray) -> dict[str, float]:
    """Connected regions of fully black/white pixels: dust, dead-pixel clusters, scratches, fills."""
    mask = ((gray <= 6) | (gray >= 249)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return {"extreme_blob_count": 0.0, "extreme_blob_area_frac": 0.0, "extreme_line_count": 0.0}
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    widths = stats[1:, cv2.CC_STAT_WIDTH].astype(np.float64)
    heights = stats[1:, cv2.CC_STAT_HEIGHT].astype(np.float64)
    fill = areas / (widths * heights + 1.0)
    elong = np.maximum(widths, heights) / (np.minimum(widths, heights) + 1.0)
    blobs = (areas >= 3) & (areas <= 800) & (fill > 0.4) & (elong < 3.0)
    lines = (areas >= 20) & (elong >= 6.0) & (np.maximum(widths, heights) > 0.1 * max(gray.shape))
    return {
        "extreme_blob_count": float(blobs.sum()),
        "extreme_blob_area_frac": float(areas[blobs].sum() / gray.size) if blobs.any() else 0.0,
        "extreme_line_count": float(lines.sum()),
    }


def thin_line_features(gray: np.ndarray) -> dict[str, float]:
    """Long, thin, high-contrast straight segments (scratches, dead lines) via top-hat + Hough."""
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    white = cv2.morphologyEx(g8, cv2.MORPH_TOPHAT, kernel)
    black = cv2.morphologyEx(g8, cv2.MORPH_BLACKHAT, kernel)
    extreme = (g8 <= 12) | (g8 >= 243)
    thin_extreme = extreme & (cv2.morphologyEx(extreme.astype(np.uint8), cv2.MORPH_OPEN, kernel) == 0)
    mask = ((white > 45) | (black > 45) | thin_extreme).astype(np.uint8) * 255
    mask[:3, :] = 0
    mask[-3:, :] = 0
    mask[:, :3] = 0
    mask[:, -3:] = 0
    min_len = int(0.12 * max(gray.shape))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, threshold=max(40, min_len // 2),
                            minLineLength=min_len, maxLineGap=4)
    count = 0 if lines is None else len(lines)
    longest = 0.0
    total = 0.0
    if lines is not None:
        seg = lines[:, 0, :].astype(np.float64)
        lengths = np.sqrt((seg[:, 2] - seg[:, 0]) ** 2 + (seg[:, 3] - seg[:, 1]) ** 2) / max(gray.shape)
        longest = float(lengths.max())
        total = float(min(lengths.sum(), 50.0))
    return {"thin_line_count": float(min(count, 200)), "thin_line_longest_frac": longest, "thin_line_total_frac": total}


def blob_anomaly_features(mean_map: np.ndarray, std_map: np.ndarray) -> dict[str, float]:
    """Mid-scale smooth blobs that differ from the surrounding background (stains, smudges):
    tile means compared with a heavily smoothed version of themselves."""
    if mean_map.shape[0] < 5 or mean_map.shape[1] < 5:
        return {"blob_anomaly_max": 0.0, "blob_anomaly_area_frac": 0.0}
    m = mean_map.astype(np.float32)
    background = cv2.GaussianBlur(m, (0, 0), 3.0, borderType=cv2.BORDER_REFLECT)
    fine = cv2.GaussianBlur(m, (0, 0), 0.7, borderType=cv2.BORDER_REFLECT)
    diff = np.abs(fine - background) / (std_map.astype(np.float32) + 12.0)
    return {"blob_anomaly_max": float(diff.max()), "blob_anomaly_area_frac": float((diff > 1.5).mean())}


def tile_anomaly(mean_map: np.ndarray, std_map: np.ndarray) -> float:
    """Largest z-score of a tile's mean against its 8-neighbourhood: occlusions / blocks stand out."""
    if mean_map.size < 9:
        return 0.0
    pad = np.pad(mean_map, 1, mode="edge")
    neigh = np.stack([pad[dy:dy + mean_map.shape[0], dx:dx + mean_map.shape[1]]
                      for dy in range(3) for dx in range(3) if not (dy == 1 and dx == 1)])
    z = np.abs(mean_map - neigh.mean(axis=0)) / (neigh.std(axis=0) + std_map + 4.0)
    return float(z.max())


def extract_features(bgr: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    f: dict[str, float] = {}

    # --- sharpness -------------------------------------------------------------------
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    lv_map = laplacian_variance_map(gray)
    f["laplacian_var"] = float(lap.var())
    f["laplacian_var_log"] = float(np.log1p(lap.var()))
    f["lap_tile_max_log"] = float(np.log1p(lv_map.max()))
    f["lap_tile_p90_log"] = float(np.log1p(np.percentile(lv_map, 90)))
    f["lap_tile_median_log"] = float(np.log1p(np.median(lv_map)))
    f["tenengrad_log"] = float(np.log1p((grad ** 2).mean()))
    f["grad_mean"] = float(grad.mean())
    f["grad_p95"] = float(np.percentile(grad, 95))
    f["fft_hf_ratio"] = fft_high_frequency_ratio(gray)
    blurred = cv2.GaussianBlur(gray, (0, 0), 2.0)
    f["reblur_ratio"] = float(np.abs(gray - blurred).mean() / (grad.mean() + EPS))
    edges = cv2.Canny(np.clip(gray, 0, 255).astype(np.uint8), 50, 150)
    f["edge_density"] = float((edges > 0).mean())

    # --- exposure -----------------------------------------------------------------------
    p1, p5, p50, p95, p99 = np.percentile(gray, [1, 5, 50, 95, 99])
    mean_map = local_mean_map(gray)
    f["brightness_mean"] = float(gray.mean())
    f["brightness_median"] = float(p50)
    f["brightness_p1"] = float(p1)
    f["brightness_p5"] = float(p5)
    f["brightness_p95"] = float(p95)
    f["brightness_p99"] = float(p99)
    f["clip_low_frac"] = float((gray <= 5).mean())
    f["clip_high_frac"] = float((gray >= 250).mean())
    f["dark_frac"] = float((gray < 40).mean())
    f["bright_frac"] = float((gray > 220).mean())
    f["dark_tile_frac"] = float((mean_map < 45).mean())
    f["bright_tile_frac"] = float((mean_map > 210).mean())
    hist = np.histogram(gray, bins=256, range=(0, 256))[0].astype(np.float64)
    p = hist / (hist.sum() + EPS)
    f["hist_entropy"] = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
    f["hist_peak_frac"] = float(p.max())
    f["unique_levels_frac"] = float((hist > 0).sum() / 256.0)

    # --- contrast -----------------------------------------------------------------------
    std_map = local_std_map(gray)
    f["rms_contrast"] = float(gray.std())
    f["dynamic_range"] = float(p99 - p1)
    f["michelson_contrast"] = float((p99 - p1) / (p99 + p1 + EPS))
    f["local_contrast_mean"] = float(std_map.mean())
    f["local_contrast_p90"] = float(np.percentile(std_map, 90))

    # --- noise --------------------------------------------------------------------------
    residual = noise_residual(gray)
    sigma = immerkaer_noise_sigma(gray)
    flat_mask = grad < np.percentile(grad, 40)
    res_flat = residual[flat_mask] if flat_mask.any() else residual
    f["noise_sigma_immerkaer"] = sigma
    f["residual_std"] = float(residual.std())
    f["residual_std_flat"] = float(res_flat.std())
    f["residual_mad_flat"] = float(np.median(np.abs(res_flat - np.median(res_flat))) * 1.4826)
    f["noise_to_signal"] = float(f["residual_std_flat"] / (grad.mean() + 1.0))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    chroma_res = np.stack([noise_residual(lab[:, :, 1]), noise_residual(lab[:, :, 2])])
    f["chroma_noise_std"] = float(chroma_res.std())
    f["impulse_frac"] = float((np.abs(residual) > 60).mean())
    res_tiles = local_std_map(residual)
    f["residual_tile_ratio"] = float(np.percentile(res_tiles, 99) / (np.median(res_tiles) + 0.5))

    # --- colour -------------------------------------------------------------------------
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float64)
    f["saturation_mean"] = float(hsv[:, :, 1].mean())
    f["saturation_std"] = float(hsv[:, :, 1].std())
    f["colorfulness"] = colorfulness(bgr)
    f["lab_a_mean"] = float(lab[:, :, 1].mean() - 128.0)
    f["lab_b_mean"] = float(lab[:, :, 2].mean() - 128.0)
    ch = bgr.astype(np.float64)
    f["channel_spread"] = float(np.abs(ch[:, :, 0] - ch[:, :, 1]).mean() + np.abs(ch[:, :, 1] - ch[:, :, 2]).mean())

    # --- corruption / artefacts ---------------------------------------------------------
    f["blockiness"] = blockiness(gray)
    f.update(flat_region_features(gray, std_map))
    f.update(line_structure_features(gray))
    f["zero_frac"] = float((gray == 0).mean())
    f["tile_anomaly_max"] = tile_anomaly(mean_map, std_map)
    f.update(flat_rectangle_features(gray))
    f.update(extreme_blob_features(gray))
    f.update(thin_line_features(gray))
    f.update(blob_anomaly_features(mean_map, std_map))

    # --- defects ------------------------------------------------------------------------
    f.update(spot_features(gray, residual, max(sigma, 1.0)))
    f["aspect_ratio"] = float(w / h)
    f["analysis_pixels_log"] = float(np.log(h * w))
    return f


FEATURE_NAMES: list[str] = list(extract_features(np.full((64, 64, 3), 128, dtype=np.uint8)).keys())


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float64)


# Human-readable subset surfaced in the API as "statistics".
DISPLAY_STATISTICS = {
    "brightness_mean": ("Mean brightness", "0-255"),
    "rms_contrast": ("RMS contrast", "0-255 std"),
    "dynamic_range": ("Dynamic range (p1-p99)", "levels"),
    "laplacian_var": ("Sharpness (Laplacian variance)", ""),
    "fft_hf_ratio": ("High-frequency energy ratio", "0-1"),
    "noise_sigma_immerkaer": ("Estimated noise sigma", "levels"),
    "residual_std_flat": ("Noise in flat regions", "levels"),
    "saturation_mean": ("Mean saturation", "0-255"),
    "colorfulness": ("Colourfulness", ""),
    "hist_entropy": ("Histogram entropy", "bits"),
    "clip_low_frac": ("Shadow clipping", "fraction"),
    "clip_high_frac": ("Highlight clipping", "fraction"),
    "blockiness": ("Blockiness ratio", ""),
    "edge_density": ("Edge density", "fraction"),
    "unique_levels_frac": ("Grey levels in use", "fraction"),
    "michelson_contrast": ("Michelson contrast", "0-1"),
}
