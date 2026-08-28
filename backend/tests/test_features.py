import numpy as np

from iq.degradations import (
    DEGRADATIONS,
    apply_plan,
    quality_score_target,
    sample_degradation_plan,
    severity_from_intensity,
)
from iq.features import FEATURE_NAMES, extract_features, features_to_vector
from iq.heatmaps import encode_png, issue_maps, render_overlay
from tests.conftest import encode


def test_feature_vector_is_finite_and_stable(clean_image):
    f = extract_features(clean_image)
    assert set(f) == set(FEATURE_NAMES)
    v = features_to_vector(f)
    assert v.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(v))
    assert np.allclose(v, features_to_vector(extract_features(clean_image)))


def test_features_handle_tiny_and_flat_images():
    tiny = np.full((8, 8, 3), 200, dtype=np.uint8)
    flat = np.zeros((300, 400, 3), dtype=np.uint8)
    for img in (tiny, flat):
        v = features_to_vector(extract_features(img))
        assert np.all(np.isfinite(v))


def test_blur_reduces_sharpness(clean_image):
    rng = np.random.default_rng(0)
    clean = extract_features(clean_image)
    blurred = extract_features(DEGRADATIONS["blur"](clean_image, 0.8, rng))
    assert blurred["laplacian_var"] < 0.2 * clean["laplacian_var"]
    assert blurred["fft_hf_ratio"] < clean["fft_hf_ratio"]


def test_exposure_moves_brightness(clean_image):
    rng = np.random.default_rng(0)
    clean = extract_features(clean_image)
    dark = extract_features(DEGRADATIONS["underexposure"](clean_image, 0.9, rng))
    bright = extract_features(DEGRADATIONS["overexposure"](clean_image, 0.9, rng))
    assert dark["brightness_mean"] < 0.4 * clean["brightness_mean"]
    assert bright["brightness_mean"] > clean["brightness_mean"]
    assert bright["clip_high_frac"] > clean["clip_high_frac"]


def test_noise_raises_noise_estimates(clean_image):
    rng = np.random.default_rng(1)
    clean = extract_features(clean_image)
    noisy = extract_features(DEGRADATIONS["noise"](clean_image, 0.7, rng))
    assert noisy["noise_sigma_immerkaer"] > 3 * clean["noise_sigma_immerkaer"]
    assert noisy["residual_std_flat"] > 3 * clean["residual_std_flat"]


def test_low_contrast_reduces_contrast(clean_image):
    rng = np.random.default_rng(0)
    clean = extract_features(clean_image)
    flat = extract_features(DEGRADATIONS["low_contrast"](clean_image, 0.9, rng))
    assert flat["rms_contrast"] < 0.4 * clean["rms_contrast"]


def test_degradations_preserve_shape_and_dtype(clean_image):
    rng = np.random.default_rng(3)
    for name, fn in DEGRADATIONS.items():
        for t in (0.1, 0.5, 1.0):
            out = fn(clean_image, t, rng)
            assert out.shape == clean_image.shape, name
            assert out.dtype == np.uint8, name


def test_plan_sampling_and_score_target():
    rng = np.random.default_rng(0)
    plans = [sample_degradation_plan(rng) for _ in range(300)]
    assert any(len(p) == 0 for p in plans)
    assert all(not ("underexposure" in p and "overexposure" in p) for p in plans)
    assert all(0.1 <= t <= 1.0 for p in plans for t in p.values())
    assert quality_score_target({}) == 100.0
    assert quality_score_target({"blur": 1.0}) < quality_score_target({"blur": 0.3}) < 100
    assert severity_from_intensity(0.1) == "low"
    assert severity_from_intensity(0.5) == "medium"
    assert severity_from_intensity(0.9) == "high"


def test_apply_plan_runs(clean_image):
    rng = np.random.default_rng(0)
    out = apply_plan(clean_image, {"blur": 0.4, "noise": 0.3, "visual_defect": 0.5}, rng)
    assert out.shape == clean_image.shape


def test_heatmaps_render(clean_image):
    maps = issue_maps(clean_image)
    assert set(maps) == set(DEGRADATIONS)
    for m in maps.values():
        assert m.min() >= 0 and m.max() <= 1
    png = encode_png(render_overlay(maps["blur"], (clean_image.shape[1], clean_image.shape[0])))
    assert png and png[:8] == b"\x89PNG\r\n\x1a\n"


def test_encode_helper(clean_image):
    assert encode(clean_image)[:2] == b"\xff\xd8"
