"""Tests for the GET /stats endpoint."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _sample_stats() -> dict:
    return {
        "total_predictions": 3,
        "average_inference_time_ms": 12.5,
        "average_mask_area_ratio": 0.08,
        "min_mask_area_ratio": 0.02,
        "max_mask_area_ratio": 0.15,
        "last_prediction_at": "2026-06-22T10:00:00+00:00",
    }


def _sample_prediction_record() -> dict:
    return {
        "id": 1,
        "prediction_id": "pred-001",
        "filename": "sample.png",
        "model_name": "unet_resnet34",
        "threshold": 0.5,
        "input_size": 384,
        "mask_area_pixels": 1000,
        "mask_area_ratio": 0.1,
        "mean_probability_in_mask": 0.85,
        "inference_time_ms": 10.5,
        "mask_path": "outputs/predictions/pred-001/mask.png",
        "overlay_path": "outputs/predictions/pred-001/overlay.png",
        "created_at": "2026-06-22T10:00:00+00:00",
    }


def test_stats_success(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Successful stats request should return aggregates and recent predictions."""
    monkeypatch.setattr("app.main.get_prediction_stats", lambda: _sample_stats())
    monkeypatch.setattr(
        "app.main.list_recent_predictions",
        lambda limit=10: [_sample_prediction_record()],
    )

    response = client.get("/stats")

    assert response.status_code == 200
    data = response.json()
    assert data["total_predictions"] == 3
    assert len(data["recent_predictions"]) == 1
    assert data["recent_predictions"][0]["prediction_id"] == "pred-001"


def test_stats_limit_is_clamped(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Limit values above 50 should be clamped before querying recent predictions."""
    captured: dict[str, int] = {}

    def fake_list_recent_predictions(limit: int = 10) -> list[dict]:
        captured["limit"] = limit
        return []

    monkeypatch.setattr("app.main.get_prediction_stats", lambda: _sample_stats())
    monkeypatch.setattr(
        "app.main.list_recent_predictions",
        fake_list_recent_predictions,
    )

    response = client.get("/stats?limit=1000")

    assert response.status_code == 200
    assert captured["limit"] == 50


def test_stats_empty(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty history should return zeroed aggregates and an empty recent list."""
    empty_stats = {
        "total_predictions": 0,
        "average_inference_time_ms": 0.0,
        "average_mask_area_ratio": 0.0,
        "min_mask_area_ratio": 0.0,
        "max_mask_area_ratio": 0.0,
        "last_prediction_at": None,
    }
    monkeypatch.setattr("app.main.get_prediction_stats", lambda: empty_stats)
    monkeypatch.setattr("app.main.list_recent_predictions", lambda limit=10: [])

    response = client.get("/stats")

    assert response.status_code == 200
    data = response.json()
    assert data["total_predictions"] == 0
    assert data["recent_predictions"] == []
    assert data["last_prediction_at"] is None
