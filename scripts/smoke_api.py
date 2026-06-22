"""Manual smoke checks for a running Breast Ultrasound Segmentation API."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import requests

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8001")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_SAMPLES_DIR = PROJECT_ROOT / "data" / "test_samples"


def _check_step(name: str, response: requests.Response) -> None:
    """Print step status and raise when the response is not successful."""
    if response.ok:
        print(f"[OK] {name} -> {response.status_code}")
        return

    print(f"[FAIL] {name} -> {response.status_code}")
    print(response.text)
    response.raise_for_status()


def main() -> int:
    benign_sample = TEST_SAMPLES_DIR / "benign_sample.png"
    malignant_sample = TEST_SAMPLES_DIR / "malignant_sample.png"

    if not benign_sample.is_file():
        print(f"Missing test sample: {benign_sample}")
        return 1
    if not malignant_sample.is_file():
        print(f"Missing test sample: {malignant_sample}")
        return 1

    print(f"API base URL: {API_BASE_URL}")
    print()

    health_response = requests.get(f"{API_BASE_URL}/health", timeout=30)
    _check_step("GET /health", health_response)

    model_info_response = requests.get(f"{API_BASE_URL}/model-info", timeout=30)
    _check_step("GET /model-info", model_info_response)

    with benign_sample.open("rb") as image_file:
        predict_response = requests.post(
            f"{API_BASE_URL}/predict",
            files={"file": (benign_sample.name, image_file, "image/png")},
            timeout=120,
        )
    _check_step("POST /predict", predict_response)
    prediction_id = predict_response.json().get("prediction_id")
    print(f"  prediction_id: {prediction_id}")

    with benign_sample.open("rb") as benign_file, malignant_sample.open("rb") as malignant_file:
        batch_response = requests.post(
            f"{API_BASE_URL}/batch_predict",
            files=[
                ("files", (benign_sample.name, benign_file, "image/png")),
                ("files", (malignant_sample.name, malignant_file, "image/png")),
            ],
            timeout=180,
        )
    _check_step("POST /batch_predict", batch_response)
    batch_payload = batch_response.json()
    print(
        f"  successful_predictions: "
        f"{batch_payload.get('successful_predictions')}/"
        f"{batch_payload.get('total_files')}",
    )

    stats_response = requests.get(f"{API_BASE_URL}/stats", timeout=30)
    _check_step("GET /stats", stats_response)
    stats_payload = stats_response.json()
    print(f"  total_predictions: {stats_payload.get('total_predictions')}")

    print()
    print("All smoke checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
