"""Tests for image preprocessing and visualization helpers."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app import config
from app.preprocessing import (
    create_overlay,
    preprocess_image,
    read_image_rgb,
    save_binary_mask,
    save_rgb_image,
)


@pytest.fixture
def temp_rgb_image(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Create a temporary RGB PNG image for preprocessing tests."""
    image_array = np.random.randint(0, 256, size=(128, 96, 3), dtype=np.uint8)
    image_path = tmp_path / 'sample.png'
    Image.fromarray(image_array, mode='RGB').save(image_path)
    return image_path, image_array


def test_read_image_rgb_returns_hwc_array(temp_rgb_image: tuple[Path, np.ndarray]) -> None:
    """Reading an image file should return an RGB array with shape [H, W, 3]."""
    image_path, expected_array = temp_rgb_image

    loaded_image = read_image_rgb(image_path)

    assert loaded_image.shape == expected_array.shape
    assert loaded_image.ndim == 3
    assert loaded_image.shape[2] == 3
    assert loaded_image.dtype == np.uint8


def test_preprocess_image_returns_expected_tensor(
    temp_rgb_image: tuple[Path, np.ndarray],
) -> None:
    """Preprocessing should return a float tensor with batch and channel dims."""
    _, image_array = temp_rgb_image

    tensor = preprocess_image(image_array)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.dtype == torch.float32
    assert tensor.shape == (1, 3, config.INPUT_SIZE, config.INPUT_SIZE)


def test_save_binary_mask_creates_file(tmp_path: Path) -> None:
    """Saving a binary mask should create a PNG file on disk."""
    mask = np.zeros((64, 48), dtype=np.uint8)
    mask[10:30, 10:30] = 1
    output_path = tmp_path / 'nested' / 'mask.png'

    saved_path = save_binary_mask(mask, output_path)

    assert saved_path == output_path
    assert output_path.is_file()

    saved_mask = np.asarray(Image.open(output_path))
    assert saved_mask.shape == mask.shape
    assert saved_mask.max() == 255
    assert saved_mask.min() == 0


def test_create_overlay_returns_same_shape_as_input() -> None:
    """Overlay output should preserve the spatial shape of the input image."""
    image = np.random.randint(0, 256, size=(100, 80, 3), dtype=np.uint8)
    mask = np.zeros((50, 40), dtype=np.uint8)
    mask[10:30, 10:25] = 1

    overlay = create_overlay(image, mask)

    assert overlay.shape == image.shape
    assert overlay.dtype == np.uint8


def test_save_rgb_image_creates_file(tmp_path: Path) -> None:
    """Saving an RGB image should create an image file on disk."""
    image = np.random.randint(0, 256, size=(32, 24, 3), dtype=np.uint8)
    output_path = tmp_path / 'nested' / 'overlay.png'

    saved_path = save_rgb_image(image, output_path)

    assert saved_path == output_path
    assert output_path.is_file()
