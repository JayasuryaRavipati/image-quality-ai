"""Write demonstration images covering each quality condition to data/samples/.

    python -m iq.make_samples [--src data/clean/kodak/kodim07.jpg] [--out data/samples]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .degradations import DEGRADATIONS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/clean/kodak/kodim07.jpg")
    parser.add_argument("--src2", default="data/clean/kodak/kodim23.jpg")
    parser.add_argument("--out", default="data/samples")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2024)
    img = cv2.imread(args.src)
    img2 = cv2.imread(args.src2)
    cv2.imwrite(str(out / "00_clean.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(out / "00_clean_2.jpg"), img2, [cv2.IMWRITE_JPEG_QUALITY, 95])
    specs = [
        ("01_blur_low", "blur", 0.2), ("02_blur_high", "blur", 0.9),
        ("03_underexposed", "underexposure", 0.7), ("04_overexposed", "overexposure", 0.7),
        ("05_noise_medium", "noise", 0.5), ("06_noise_high", "noise", 0.95),
        ("07_low_contrast", "low_contrast", 0.8), ("08_corruption_blocks", "corruption", 0.6),
        ("09_defect_scratches", "visual_defect", 0.6),
    ]
    for name, issue, t in specs:
        cv2.imwrite(str(out / f"{name}.jpg"), DEGRADATIONS[issue](img, t, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
    # deterministic sub-kinds for the corruption / defect showcase
    cv2.imwrite(str(out / "10_corruption_jpeg_q5.jpg"), img2, [cv2.IMWRITE_JPEG_QUALITY, 5])
    occl = img2.copy()
    h, w = occl.shape[:2]
    occl[h // 3:h // 3 + h // 4, w // 4:w // 4 + w // 3] = (30, 30, 30)
    cv2.imwrite(str(out / "11_defect_occlusion.png"), occl)
    combo = DEGRADATIONS["noise"](DEGRADATIONS["blur"](img2, 0.4, rng), 0.4, rng)
    cv2.imwrite(str(out / "12_blur_and_noise.jpg"), combo, [cv2.IMWRITE_JPEG_QUALITY, 95])
    truncated = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    (out / "13_truncated_file.jpg").write_bytes(truncated[: len(truncated) // 2])
    print(f"wrote {len(list(out.iterdir()))} sample images to {out}")


if __name__ == "__main__":
    main()
