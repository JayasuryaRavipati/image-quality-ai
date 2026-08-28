
import numpy as np

from iq.degradations import DEGRADATIONS
from tests.conftest import encode


def test_health(app_client):
    r = app_client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"]


def test_model_card(app_client):
    r = app_client.get("/api/v1/model")
    assert r.status_code == 200
    body = r.json()
    assert len(body["issue_types"]) == 7
    assert "test" in body["metrics"]


def test_analyze_clean_image_roundtrip(app_client, clean_image):
    r = app_client.post("/api/v1/analyses", files={"file": ("clean.jpg", encode(clean_image), "image/jpeg")})
    assert r.status_code == 201, r.text
    body = r.json()
    assert 0 <= body["quality_score"] <= 100
    assert body["quality_label"] in ("ACCEPTABLE", "DEGRADED", "DEFECTIVE")
    assert isinstance(body["issues"], list) and isinstance(body["statistics"], list)
    for issue in body["issues"]:
        assert set(issue) >= {"type", "severity", "confidence", "uncertainty", "evidence"}
        assert 0 <= issue["confidence"] <= 1
    assert body["image"]["width"] == clean_image.shape[1]

    got = app_client.get(f"/api/v1/analyses/{body['id']}")
    assert got.status_code == 200 and got.json()["id"] == body["id"]
    assert app_client.get(body["preview_url"]).headers["content-type"] == "image/jpeg"
    assert app_client.get(f"/api/v1/analyses/{body['id']}/thumbnail").status_code == 200
    assert app_client.get(body["image_url"]).status_code == 200
    for hm in body["heatmaps"]:
        assert app_client.get(body["heatmap_url_template"].replace("{issue}", hm)).headers["content-type"] == "image/png"


def test_analyze_detects_strong_blur_and_darkness(app_client, clean_image):
    rng = np.random.default_rng(0)
    blurred = DEGRADATIONS["blur"](clean_image, 0.9, rng)
    r = app_client.post("/api/v1/analyses", files={"file": ("blur.png", encode(blurred, ".png"), "image/png")})
    assert r.status_code == 201
    body = r.json()
    assert "blur" in [i["type"] for i in body["issues"]]
    assert body["quality_label"] in ("DEGRADED", "DEFECTIVE")

    dark = DEGRADATIONS["underexposure"](clean_image, 0.9, rng)
    r = app_client.post("/api/v1/analyses", files={"file": ("dark.jpg", encode(dark), "image/jpeg")})
    assert "underexposure" in [i["type"] for i in r.json()["issues"]]


def test_invalid_uploads(app_client):
    r = app_client.post("/api/v1/analyses", files={"file": ("x.txt", b"hello world", "text/plain")})
    assert r.status_code == 415
    r = app_client.post("/api/v1/analyses", files={"file": ("x.jpg", b"not really a jpeg", "image/jpeg")})
    assert r.status_code == 422
    r = app_client.post("/api/v1/analyses", files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert r.status_code == 400
    r = app_client.post("/api/v1/analyses")
    assert r.status_code == 422 and "file" in r.json()["detail"].lower()
    r = app_client.post("/api/v1/analyses", files={"file": ("big.jpg", b"\xff\xd8" + b"0" * (3 * 1024 * 1024), "image/jpeg")})
    assert r.status_code == 413


def test_truncated_file_is_reported_as_corruption(app_client, clean_image):
    data = encode(clean_image)
    r = app_client.post("/api/v1/analyses", files={"file": ("trunc.jpg", data[: len(data) // 2], "image/jpeg")})
    assert r.status_code == 201
    body = r.json()
    assert body["quality_label"] == "DEFECTIVE"
    assert "corruption" in [i["type"] for i in body["issues"]]
    assert body["warnings"]


def test_batch_mixed(app_client, clean_image):
    files = [
        ("files", ("a.jpg", encode(clean_image), "image/jpeg")),
        ("files", ("bad.jpg", b"garbage", "image/jpeg")),
    ]
    r = app_client.post("/api/v1/analyses/batch", files=files)
    assert r.status_code == 207
    body = r.json()
    assert body["succeeded"] == 1 and body["failed"] == 1
    assert body["items"][1]["error"]


def test_history_list_filter_and_delete(app_client, clean_image):
    r = app_client.get("/api/v1/analyses?limit=5")
    assert r.status_code == 200
    page = r.json()
    assert page["total"] >= 1 and len(page["items"]) <= 5
    first = page["items"][0]
    assert {"id", "quality_score", "quality_label", "issue_types", "preview_url"} <= set(first)

    assert app_client.get("/api/v1/analyses?label=NOPE").status_code == 422
    assert app_client.get("/api/v1/analyses?issue=unknown").status_code == 400
    assert app_client.get("/api/v1/analyses?label=DEFECTIVE").status_code == 200

    assert app_client.delete(f"/api/v1/analyses/{first['id']}").status_code == 204
    assert app_client.get(f"/api/v1/analyses/{first['id']}").status_code == 404
    assert app_client.delete(f"/api/v1/analyses/{first['id']}").status_code == 404
