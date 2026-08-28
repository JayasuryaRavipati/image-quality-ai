"""Decoding and validation of uploaded image bytes."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

from . import ANALYSIS_MAX_SIDE

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"}
MAX_PIXELS = 40_000_000


class ImageDecodeError(ValueError):
    """Raised when bytes cannot be decoded into a usable image."""


@dataclass
class DecodedImage:
    bgr: np.ndarray          # analysis-size image (long side <= ANALYSIS_MAX_SIDE)
    original_bgr: np.ndarray # full-resolution decoded image
    width: int
    height: int
    format: str
    mode: str
    truncated: bool          # file ended early but was still decodable


def decode_image(data: bytes) -> DecodedImage:
    if not data:
        raise ImageDecodeError("Empty file")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = (probe.format or "").upper()
            if fmt not in SUPPORTED_FORMATS:
                raise ImageDecodeError(f"Unsupported image format: {fmt or 'unknown'}")
            if probe.width * probe.height > MAX_PIXELS:
                raise ImageDecodeError("Image exceeds the maximum supported resolution")
            width, height, mode = probe.width, probe.height, probe.mode
    except UnidentifiedImageError as exc:
        raise ImageDecodeError("File is not a recognisable image") from exc
    except ImageDecodeError:
        raise
    except Exception as exc:
        raise ImageDecodeError(f"Unable to read image: {exc}") from exc

    truncated = False
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            rgb = im.convert("RGB")
            arr = np.asarray(rgb)
    except Exception:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                rgb = im.convert("RGB")
                arr = np.asarray(rgb)
            truncated = True
        except Exception as exc:
            raise ImageDecodeError(f"Image data is corrupted and cannot be decoded: {exc}") from exc
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = False

    if arr.size == 0 or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ImageDecodeError("Image is too small to analyse (minimum 8x8 pixels)")

    original = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return DecodedImage(
        bgr=resize_for_analysis(original),
        original_bgr=original,
        width=width,
        height=height,
        format=fmt,
        mode=mode,
        truncated=truncated,
    )


def resize_for_analysis(bgr: np.ndarray, max_side: int = ANALYSIS_MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return bgr
    return cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
