"""Generate the labelled feature dataset from clean images via synthetic degradations.

Split is by *source image* so evaluation images are never seen in training:
  * kodak      -> train / test split (deterministic, by image index)
  * sipi       -> train / test split (every 4th image held out)
  * skimage    -> entirely held out as an out-of-domain test set
Each generated sample stores: features, per-issue intensity (0 = absent), target score, split.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import ANALYSIS_MAX_SIDE, ISSUE_TYPES
from .degradations import apply_plan, quality_score_target, sample_degradation_plan
from .features import FEATURE_NAMES, extract_features, features_to_vector
from .imageio import resize_for_analysis

KODAK_TEST_IDS = {2, 7, 11, 14, 19, 23}  # 6 of 24 Kodak images held out (never used for training)
SIPI_TEST_EVERY = 4                         # every 4th USC-SIPI image (sorted by name) is held out


def random_view(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random crop (50-100 % of each side) + random flip + random analysis scale."""
    h, w = img.shape[:2]
    ch, cw = int(h * rng.uniform(0.5, 1.0)), int(w * rng.uniform(0.5, 1.0))
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    view = img[y:y + ch, x:x + cw]
    if rng.random() < 0.5:
        view = view[:, ::-1]
    max_side = int(rng.choice([ANALYSIS_MAX_SIDE, ANALYSIS_MAX_SIDE, 512, 384]))
    view = resize_for_analysis(np.ascontiguousarray(view), max_side)
    return view


def generate_for_image(args: tuple[str, str, int, int]) -> list[dict]:
    path, split, n_samples, seed = args
    rng = np.random.default_rng(seed)
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    rows: list[dict] = []
    if img is None:
        return rows
    for _ in range(n_samples):
        view = random_view(img, rng)
        plan = sample_degradation_plan(rng)
        kinds: dict[str, str] = {}
        degraded = apply_plan(view, plan, rng, kinds)
        feats = extract_features(degraded)
        rows.append({
            "source": Path(path).name,
            "split": split,
            "features": features_to_vector(feats).tolist(),
            "intensities": {k: plan.get(k, 0.0) for k in ISSUE_TYPES},
            "kinds": kinds,
            "score": quality_score_target(plan),
        })
    return rows


def build(clean_dir: Path, out_path: Path, samples_train: int, samples_test: int, seed: int, workers: int) -> None:
    jobs: list[tuple[str, str, int, int]] = []
    for idx, path in enumerate(sorted((clean_dir / "kodak").glob("*"))):
        kid = int("".join(ch for ch in path.stem if ch.isdigit()) or idx)
        split = "test" if kid in KODAK_TEST_IDS else "train"
        n = samples_test if split == "test" else samples_train
        jobs.append((str(path), split, n, seed + idx))
    for idx, path in enumerate(sorted((clean_dir / "sipi").glob("*"))):
        split = "test" if idx % SIPI_TEST_EVERY == SIPI_TEST_EVERY - 1 else "train"
        n = samples_test if split == "test" else samples_train
        jobs.append((str(path), split, n, seed + 500 + idx))
    for idx, path in enumerate(sorted((clean_dir / "skimage").glob("*"))):
        jobs.append((str(path), "test_ood", samples_test, seed + 1000 + idx))
    if not jobs:
        raise SystemExit(f"no clean images found under {clean_dir}")

    t0 = time.time()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(generate_for_image, jobs):
            rows.extend(chunk)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"feature_names": FEATURE_NAMES, "issue_types": ISSUE_TYPES, "rows": rows,
               "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": seed}
    out_path.write_text(json.dumps(payload))
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    print(f"wrote {len(rows)} samples to {out_path} in {time.time() - t0:.1f}s: {counts}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", default="data/clean")
    parser.add_argument("--out", default="data/dataset.json")
    parser.add_argument("--samples-train", type=int, default=70)
    parser.add_argument("--samples-test", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    build(Path(a.clean_dir), Path(a.out), a.samples_train, a.samples_test, a.seed, a.workers)


if __name__ == "__main__":
    main()
