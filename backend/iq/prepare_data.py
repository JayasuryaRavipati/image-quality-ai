"""Build the clean-image corpus used for synthetic degradation training.

Sources:
  * Kodak Lossless True Color Image Suite (24 images, 768x512, released for unrestricted use)
    - downloaded into data/raw_kodak by `make fetch-data`
  * USC-SIPI image database, 'misc' and 'aerials' volumes (public research images)
    - downloaded into data/raw_sipi by `make fetch-data`
  * scikit-image bundled sample photographs (ships with the package, no network needed)

Kodak and USC-SIPI are split by image into train/test; the scikit-image photos form a
second, fully out-of-domain test set.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from skimage import data as skdata

SKIMAGE_PHOTOS = [
    "astronaut",
    "coffee",
    "chelsea",
    "rocket",
    "hubble_deep_field",
    "immunohistochemistry",
    "moon",
    "camera",
    "coins",
    "brick",
    "grass",
    "gravel",
    "page",
    "text",
    "clock",
    "cell",
]


def prepare_kodak(raw_dir: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(raw_dir.glob("*.png")):
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.imwrite(str(out_dir / f"{src.stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 96])
        count += 1
    return count


def prepare_skimage(out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for name in SKIMAGE_PHOTOS:
        try:
            arr = getattr(skdata, name)()
        except Exception:
            continue
        if arr.dtype == bool or arr.ndim not in (2, 3):
            continue
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.dtype != np.uint8:
            arr = (255 * (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6)).astype(np.uint8)
        arr = arr[:, :, :3]
        if min(arr.shape[:2]) < 256:
            continue
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_dir / f"{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
        count += 1
    return count


def prepare_sipi(raw_dir: Path, out_dir: Path) -> int:
    """USC-SIPI 'misc' and 'aerials' volumes (TIFF), converted to 8-bit JPEG q96."""
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(raw_dir.glob("*.tif*")):
        try:
            from PIL import Image

            with Image.open(src) as im:
                im.load()
                arr = np.asarray(im.convert("RGB"))
        except Exception:
            continue
        if min(arr.shape[:2]) < 256:
            continue
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        if max(bgr.shape[:2]) > 1024:
            s = 1024 / max(bgr.shape[:2])
            bgr = cv2.resize(bgr, (round(bgr.shape[1] * s), round(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA)
        name = src.stem.replace(".", "_")
        cv2.imwrite(str(out_dir / f"sipi_{name}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 96])
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-kodak", default="data/raw_kodak")
    parser.add_argument("--raw-sipi", default="data/raw_sipi")
    parser.add_argument("--out", default="data/clean")
    args = parser.parse_args()
    out = Path(args.out)
    n_kodak = prepare_kodak(Path(args.raw_kodak), out / "kodak")
    n_sipi = prepare_sipi(Path(args.raw_sipi), out / "sipi")
    n_sk = prepare_skimage(out / "skimage")
    print(f"prepared {n_kodak} kodak, {n_sipi} USC-SIPI and {n_sk} scikit-image images into {out}")


if __name__ == "__main__":
    main()
