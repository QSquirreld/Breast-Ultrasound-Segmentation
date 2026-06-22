"""Tests for the POST /predict endpoint."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), color="red").save(buffer, format="PNG")
    return buffer.getvalue()


def _sample_inference_result() -> dict:
    return {
        "prediction_id": "pred-test-001",
        "filename": "sample.png",
        "model_name": "unet_resnet34",
        "threshold": 0.5,
        "input_size": 384,
        "mask_area_pixels": 1234,
        "mask_area_ratio": 0.05,
        "mean_probability_in_mask": 0.91,
        "inference_time_ms": 9.8,
        "mask_path": "outputs/predictions/pred-test-001/mask.png",
        "overlay_path": "outputs/predictions/pred-test-001/overlay.png",
    }


def test_predict_success(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Successful upload should return prediction metadata and database ID."""
    monkeypatch.setattr(
        "app.main.run_inference",
        lambda image_path: _sample_inference_result(),
    )
    monkeypatch.setattr("app.main.save_prediction_record", lambda result: 1)

    response = client.post(
        "/predict",
        files={"file": ("sample.png", _make_png_bytes(), "image/png")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["database_id"] == 1

    expected = _sample_inference_result()
    for key, value in expected.items():
        assert data[key] == value


def test_predict_invalid_file_type(client: TestClient) -> None:
    """Non-image uploads should be rejected before inference."""
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 400
