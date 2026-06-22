"""Smoke tests for the FastAPI inference service."""

import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok_status() -> None:
    """Health check should return configured service metadata."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_name": "unet_resnet34",
        "input_size": 384,
        "threshold": 0.5,
        "postprocessing_enabled": False,
    }


def test_model_info_endpoint_returns_model_metadata() -> None:
    """Model info should load checkpoint and return configured metadata."""
    if not config.FINAL_CHECKPOINT_PATH.exists():
        pytest.skip("Final model checkpoint is not available.")

    response = client.get("/model-info")

    assert response.status_code == 200
    payload = response.json()
    assert payload["model_name"] == "unet_resnet34"
    assert payload["architecture"] == "Unet"
    assert payload["encoder_name"] == "resnet34"
    assert payload["checkpoint_exists"] is True
    assert payload["input_size"] == 384
    assert payload["threshold"] == 0.5
