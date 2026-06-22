"""Inference pipeline for single-image and batch prediction."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from app import config
from app.model import get_model_singleton
from app.preprocessing import (
    create_overlay,
    preprocess_image,
    read_image_rgb,
    save_binary_mask,
    save_rgb_image,
)
from app.utils import ensure_directory, generate_prediction_id


def _path_to_response_string(path: Path) -> str:
    """Return a project-relative path when possible, otherwise an absolute path."""
    try:
        return path.relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def run_inference(
    image_path: Path,
    output_dir: Path | None = None,
) -> dict:
    """
    Run the full inference pipeline on a single image file.

    Steps:
    - read and preprocess the input image;
    - forward pass through the cached model;
    - apply sigmoid and threshold;
    - compute mask statistics;
    - save binary mask and overlay artifacts.

    Args:
        image_path: Path to the input image file.
        output_dir: Optional parent directory for artifacts. When omitted, results
            are stored under ``outputs/predictions/{prediction_id}/``. When
            provided, results are stored under ``output_dir/{prediction_id}/``.

    Returns:
        Dictionary with prediction metadata and artifact paths.
    """
    image_rgb = read_image_rgb(image_path)
    input_tensor = preprocess_image(image_rgb)

    model = get_model_singleton()
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)

    start_time = time.perf_counter()
    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)
    inference_time_ms = (time.perf_counter() - start_time) * 1000.0

    binary_mask = (
        (probabilities >= config.THRESHOLD)
        .squeeze(0)
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    mask_area_pixels = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)
    mask_area_ratio = mask_area_pixels / total_pixels

    probability_map = probabilities.squeeze(0).squeeze(0).cpu().numpy()
    if mask_area_pixels > 0:
        mean_probability_in_mask = float(
            probability_map[binary_mask.astype(bool)].mean(),
        )
    else:
        mean_probability_in_mask = 0.0

    prediction_id = generate_prediction_id()
    if output_dir is None:
        result_dir = config.PREDICTIONS_DIR / prediction_id
    else:
        result_dir = output_dir / prediction_id

    ensure_directory(result_dir)

    mask_file = result_dir / "mask.png"
    overlay_file = result_dir / "overlay.png"

    saved_mask_path = save_binary_mask(binary_mask, mask_file)
    overlay_image = create_overlay(image_rgb, binary_mask)
    saved_overlay_path = save_rgb_image(overlay_image, overlay_file)

    return {
        "prediction_id": prediction_id,
        "filename": image_path.name,
        "model_name": config.MODEL_NAME,
        "threshold": config.THRESHOLD,
        "input_size": config.INPUT_SIZE,
        "mask_area_pixels": mask_area_pixels,
        "mask_area_ratio": mask_area_ratio,
        "mean_probability_in_mask": mean_probability_in_mask,
        "inference_time_ms": inference_time_ms,
        "mask_path": _path_to_response_string(saved_mask_path),
        "overlay_path": _path_to_response_string(saved_overlay_path),
    }


def run_batch_inference(
    image_paths: list[Path],
    output_dir: Path | None = None,
) -> list[dict]:
    """
    Run inference on multiple image files.

    Args:
        image_paths: List of paths to input image files.
        output_dir: Optional shared parent directory. Each result is stored in
            ``output_dir/{prediction_id}/``.

    Returns:
        List of prediction result dictionaries.
    """
    return [
        run_inference(image_path, output_dir=output_dir)
        for image_path in image_paths
    ]
