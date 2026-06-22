"""Tests for the POST /batch_predict endpoint."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _make_png_bytes(width: int = 64, height: int = 64, color: str = "red") -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def _sample_inference_result(
    prediction_id: str,
    filename: str,
) -> dict:
    return {
        "prediction_id": prediction_id,
        "filename": filename,
        "model_name": "unet_resnet34",
        "threshold": 0.5,
        "input_size": 384,
        "mask_area_pixels": 1234,
        "mask_area_ratio": 0.05,
        "mean_probability_in_mask": 0.91,
        "inference_time_ms": 9.8,
        "mask_path": f"outputs/predictions/{prediction_id}/mask.png",
        "overlay_path": f"outputs/predictions/{prediction_id}/overlay.png",
    }


def test_batch_predict_success(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Successful batch upload should return metadata for each file."""
    results_queue = [
        _sample_inference_result("pred-test-001", "sample1.png"),
        _sample_inference_result("pred-test-002", "sample2.png"),
    ]
    database_ids = iter([1, 2])
    call_index = {"value": 0}

    def fake_run_inference(image_path):
        result = results_queue[call_index["value"]]
        call_index["value"] += 1
        return result

    monkeypatch.setattr("app.main.run_inference", fake_run_inference)
    monkeypatch.setattr(
        "app.main.save_prediction_record",
        lambda result: next(database_ids),
    )

    response = client.post(
        "/batch_predict",
        files=[
            ("files", ("sample1.png", _make_png_bytes(color="red"), "image/png")),
            ("files", ("sample2.png", _make_png_bytes(color="blue"), "image/png")),
        ],
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 2
    assert data["successful_predictions"] == 2
    assert len(data["predictions"]) == 2
    assert data["predictions"][0]["database_id"] == 1
    assert data["predictions"][0]["prediction_id"] == "pred-test-001"
    assert data["predictions"][1]["database_id"] == 2
    assert data["predictions"][1]["prediction_id"] == "pred-test-002"


def test_batch_predict_invalid_file_type(client: TestClient) -> None:
    """Non-image uploads should be rejected before inference."""
    response = client.post(
        "/batch_predict",
        files=[
            ("files", ("sample.png", _make_png_bytes(), "image/png")),
            ("files", ("notes.txt", b"not an image", "text/plain")),
        ],
    )

    assert response.status_code == 400
