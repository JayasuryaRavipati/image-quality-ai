import os
from pathlib import Path

import cv2
import numpy as np
import pytest

os.environ.setdefault("OMP_NUM_THREADS", "2")

BACKEND_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def clean_image() -> np.ndarray:
    path = BACKEND_DIR / "data" / "clean" / "kodak" / "kodim05.jpg"
    if path.exists():
        return cv2.imread(str(path), cv2.IMREAD_COLOR)
    rng = np.random.default_rng(0)
    base = rng.integers(40, 220, (384, 512, 3), dtype=np.uint8)
    return cv2.GaussianBlur(base, (0, 0), 1.2)


def encode(bgr: np.ndarray, ext: str = ".jpg", quality: int = 95) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, bgr, params)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="session")
def app_client(tmp_path_factory):
    """TestClient with an isolated SQLite DB + upload dir. Requires the trained model artifact."""
    model_path = BACKEND_DIR / "models" / "quality_model.joblib"
    if not model_path.exists():
        pytest.skip("model artifact not trained yet (run `make train`)")
    tmp = tmp_path_factory.mktemp("iqtest")
    os.environ["IQ_DATABASE_URL"] = f"sqlite:///{tmp / 'test.db'}"
    os.environ["IQ_UPLOAD_DIR"] = str(tmp / "uploads")
    os.environ["IQ_MODEL_PATH"] = str(model_path)
    os.environ["IQ_MAX_UPLOAD_MB"] = "2"
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        yield client
