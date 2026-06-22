"""Image preprocessing for model inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from app import config

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OVERLAY_COLOR = np.array([255, 0, 0], dtype=np.float32)


def read_image_rgb(image_path: Path) -> np.ndarray:
    """
    Read an image file and return it as an RGB numpy array.

    Args:
        image_path: Path to the input image file.

    Returns:
        RGB image with shape ``[H, W, 3]`` and dtype ``uint8``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f'Image file not found: {image_path}')

    try:
        with Image.open(image_path) as image:
            image.load()
            rgb_image = image.convert('RGB')
    except OSError as exc:
        raise ValueError(f'File is not a valid image: {image_path}') from exc

    array = np.asarray(rgb_image, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f'Expected RGB image with shape [H, W, 3]: {image_path}')

    return array


def preprocess_image(image: np.ndarray) -> torch.Tensor:
    """
    Prepare an RGB image for model inference.

    Pipeline:
    - resize to ``config.INPUT_SIZE``;
    - normalize with ImageNet mean/std;
    - convert to tensor with shape ``[1, 3, H, W]``.

    Args:
        image: RGB image with shape ``[H, W, 3]``.

    Returns:
        Preprocessed input tensor with dtype ``torch.float32``.

    Raises:
        ValueError: If the input image does not have shape ``[H, W, 3]``.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f'Expected RGB image with shape [H, W, 3], got {image.shape}.',
        )

    resized = cv2.resize(
        image,
        (config.INPUT_SIZE, config.INPUT_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    image_float = resized.astype(np.float32) / 255.0
    normalized = (image_float - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)

    return tensor.to(dtype=torch.float32)


def save_binary_mask(mask: np.ndarray, output_path: Path) -> Path:
    """
    Save a binary segmentation mask as an 8-bit PNG image.

    Args:
        mask: Binary mask with shape ``[H, W]`` and values ``0/1`` or ``bool``.
        output_path: Destination file path.

    Returns:
        Path to the saved mask image.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_uint8 = (mask.astype(bool).astype(np.uint8)) * 255
    Image.fromarray(mask_uint8, mode='L').save(output_path)
    return output_path


def create_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Blend a binary mask over an RGB image for visualization.

    Args:
        image: RGB image with shape ``[H, W, 3]``.
        mask: Binary mask with shape ``[H, W]``.
        alpha: Blending factor for the highlight color.

    Returns:
        RGB overlay image with shape ``[H, W, 3]`` and dtype ``uint8``.

    Raises:
        ValueError: If the input image does not have shape ``[H, W, 3]``.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f'Expected RGB image with shape [H, W, 3], got {image.shape}.',
        )

    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8),
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    if image.dtype == np.uint8:
        image_float = image.astype(np.float32)
    elif image.max() <= 1.0:
        image_float = np.clip(image, 0.0, 1.0).astype(np.float32) * 255.0
    else:
        image_float = image.astype(np.float32)

    mask_bool = mask.astype(bool)
    overlay = image_float.copy()
    overlay[mask_bool] = (
        image_float[mask_bool] * (1.0 - alpha) + OVERLAY_COLOR * alpha
    )

    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_rgb_image(image: np.ndarray, output_path: Path) -> Path:
    """
    Save an RGB image array to disk.

    Args:
        image: RGB image with shape ``[H, W, 3]``.
        output_path: Destination file path.

    Returns:
        Path to the saved image file.

    Raises:
        ValueError: If the input image does not have shape ``[H, W, 3]``.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f'Expected RGB image with shape [H, W, 3], got {image.shape}.',
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8), mode='RGB').save(output_path)
    return output_path
