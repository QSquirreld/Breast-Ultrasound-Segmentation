"""Tests for the core inference pipeline."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import config
from app.inference import run_batch_inference, run_inference


def _resolve_result_path(path_value: str) -> Path:
    """Resolve a result path that may be stored relative to the project root."""
    path = Path(path_value)
    if path.is_file():
        return path
    return config.PROJECT_ROOT / path


@pytest.fixture
def temp_rgb_image(tmp_path: Path) -> Path:
    """Create a temporary RGB PNG image for inference tests."""
    image_array = np.random.randint(0, 256, size=(256, 320, 3), dtype=np.uint8)
    image_path = tmp_path / "sample.png"
    Image.fromarray(image_array, mode="RGB").save(image_path)
    return image_path


def test_run_inference_creates_artifacts(
    temp_rgb_image: Path,
    tmp_path: Path,
) -> None:
    """Inference should return metadata and save mask and overlay artifacts."""
    if not config.FINAL_CHECKPOINT_PATH.exists():
        pytest.skip("Final model checkpoint is not available.")

    result = run_inference(temp_rgb_image, output_dir=tmp_path / "predictions")

    assert result["prediction_id"]
    assert result["filename"] == temp_rgb_image.name
    assert result["model_name"] == config.MODEL_NAME
    assert result["threshold"] == config.THRESHOLD
    assert result["input_size"] == config.INPUT_SIZE
    assert 0.0 <= result["mask_area_ratio"] <= 1.0
    assert result["inference_time_ms"] > 0

    result_dir = tmp_path / "predictions" / result["prediction_id"]
    assert result_dir.is_dir()

    mask_path = _resolve_result_path(result["mask_path"])
    overlay_path = _resolve_result_path(result["overlay_path"])

    assert mask_path.is_file()
    assert overlay_path.is_file()
    assert mask_path.parent == result_dir
    assert overlay_path.parent == result_dir


def test_run_batch_inference_uses_prediction_id_subdirectories(
    temp_rgb_image: Path,
    tmp_path: Path,
) -> None:
    """Batch inference should store each result in output_dir / prediction_id."""
    if not config.FINAL_CHECKPOINT_PATH.exists():
        pytest.skip("Final model checkpoint is not available.")

    second_image = tmp_path / "second.png"
    Image.fromarray(
        np.random.randint(0, 256, size=(240, 300, 3), dtype=np.uint8),
        mode="RGB",
    ).save(second_image)

    batch_dir = tmp_path / "batch"
    results = run_batch_inference(
        [temp_rgb_image, second_image],
        output_dir=batch_dir,
    )

    assert len(results) == 2
    prediction_ids = {result["prediction_id"] for result in results}
    assert len(prediction_ids) == 2

    for result in results:
        result_dir = batch_dir / result["prediction_id"]
        assert result_dir.is_dir()
        assert (result_dir / "mask.png").is_file()
        assert (result_dir / "overlay.png").is_file()
