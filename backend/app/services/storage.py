from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from ..config import settings

PREVIEW_MAX_SIDE = 1024
THUMB_MAX_SIDE = 320


class AnalysisStorage:
    """Files for one analysis live in <upload_dir>/<analysis_id>/."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or settings.upload_dir)
        self.root.mkdir(parents=True, exist_ok=True)

    def dir_for(self, analysis_id: str) -> Path:
        d = self.root / analysis_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_original(self, analysis_id: str, data: bytes, ext: str) -> Path:
        path = self.dir_for(analysis_id) / f"original{ext}"
        path.write_bytes(data)
        return path

    def save_preview(self, analysis_id: str, bgr: np.ndarray) -> Path:
        d = self.dir_for(analysis_id)
        preview = _fit(bgr, PREVIEW_MAX_SIDE)
        cv2.imwrite(str(d / "preview.jpg"), preview, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(d / "thumb.jpg"), _fit(bgr, THUMB_MAX_SIDE), [cv2.IMWRITE_JPEG_QUALITY, 82])
        return d / "preview.jpg"

    def save_heatmap(self, analysis_id: str, issue: str, png: bytes) -> Path:
        path = self.dir_for(analysis_id) / f"heatmap_{issue}.png"
        path.write_bytes(png)
        return path

    def find(self, analysis_id: str, name: str) -> Path | None:
        d = self.root / analysis_id
        if not d.is_dir():
            return None
        if name == "original":
            matches = sorted(d.glob("original.*"))
            return matches[0] if matches else None
        p = d / name
        return p if p.is_file() else None

    def delete(self, analysis_id: str) -> None:
        shutil.rmtree(self.root / analysis_id, ignore_errors=True)


def _fit(bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
