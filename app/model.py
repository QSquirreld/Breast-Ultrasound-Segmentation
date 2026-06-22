"""Model creation and checkpoint loading utilities."""

from __future__ import annotations

import torch
import segmentation_models_pytorch as smp

from app import config

_cached_model: torch.nn.Module | None = None


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def extract_state_dict(checkpoint: object) -> dict:
    """
    Extract a model state dict from supported checkpoint formats.

    Args:
        checkpoint: Raw object loaded from a PyTorch checkpoint file.

    Returns:
        Model state dictionary.

    Raises:
        TypeError: If checkpoint is not a dictionary.
        ValueError: If no valid state dict can be extracted.
    """
    if not isinstance(checkpoint, dict):
        msg = f"Expected checkpoint dict, got {type(checkpoint).__name__}."
        raise TypeError(msg)

    for key in ("model_state_dict", "state_dict", "model"):
        nested = checkpoint.get(key)
        if isinstance(nested, dict):
            return nested

    if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
        return checkpoint

    msg = "Checkpoint does not contain a recognizable model state dict."
    raise ValueError(msg)


def strip_module_prefix(state_dict: dict) -> dict:
    """
    Remove DataParallel ``module.`` prefix from state dict keys when present.

    Args:
        state_dict: Original model state dictionary.

    Returns:
        State dictionary with normalized parameter names.
    """
    if not any(key.startswith("module.") for key in state_dict):
        return state_dict

    return {
        key.removeprefix("module."): value for key, value in state_dict.items()
    }


def build_model() -> torch.nn.Module:
    """Create an uninitialized U-Net model with the project configuration."""
    return smp.Unet(
        encoder_name=config.ENCODER_NAME,
        encoder_weights=config.ENCODER_WEIGHTS,
        in_channels=config.IN_CHANNELS,
        classes=config.CLASSES,
        activation=None,
    )


def load_model() -> torch.nn.Module:
    """
    Build the model and load weights from the final checkpoint.

    Returns:
        Model moved to the selected device and set to evaluation mode.

    Raises:
        FileNotFoundError: If the checkpoint file is missing.
        ValueError: If the checkpoint format is unsupported.
    """
    if not config.FINAL_CHECKPOINT_PATH.exists():
        msg = f"Checkpoint not found: {config.FINAL_CHECKPOINT_PATH}"
        raise FileNotFoundError(msg)

    device = get_device()
    model = build_model()
    try:
        checkpoint = torch.load(
            config.FINAL_CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            config.FINAL_CHECKPOINT_PATH,
            map_location="cpu",
        )
    state_dict = strip_module_prefix(extract_state_dict(checkpoint))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_model_singleton() -> torch.nn.Module:
    """
    Return a cached model instance loaded once per process.

    Returns:
        Cached PyTorch model ready for inference.
    """
    global _cached_model

    if _cached_model is None:
        _cached_model = load_model()

    return _cached_model


def get_model_info() -> dict:
    """
    Return metadata about the configured segmentation model.

    Returns:
        Dictionary with model name, architecture, checkpoint and runtime info.
    """
    device = get_device()
    if _cached_model is not None:
        device = next(_cached_model.parameters()).device

    checkpoint_relative = config.FINAL_CHECKPOINT_PATH.relative_to(
        config.PROJECT_ROOT,
    ).as_posix()

    return {
        "model_name": config.MODEL_NAME,
        "architecture": config.ARCHITECTURE,
        "encoder_name": config.ENCODER_NAME,
        "checkpoint_path": checkpoint_relative,
        "checkpoint_exists": config.FINAL_CHECKPOINT_PATH.exists(),
        "device": str(device),
        "input_size": config.INPUT_SIZE,
        "threshold": config.THRESHOLD,
        "postprocessing_enabled": config.POSTPROCESSING_ENABLED,
    }
