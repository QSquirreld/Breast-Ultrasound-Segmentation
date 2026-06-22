"""Shared utility helpers for the inference service."""

from __future__ import annotations

import re
import uuid
from pathlib import Path


def generate_prediction_id() -> str:
    """Generate a unique identifier for a prediction artifact set."""
    return uuid.uuid4().hex


def safe_filename(filename: str) -> str:
    """
    Sanitize a user-provided filename for safe filesystem storage.

    Args:
        filename: Original uploaded filename.

    Returns:
        Sanitized filename without path traversal or unsafe characters.
    """
    name = Path(filename).name
    sanitized = re.sub(r"[^\w.\-]", "_", name, flags=re.UNICODE)
    return sanitized or "upload.png"


def ensure_directory(path: Path) -> Path:
    """
    Create a directory if it does not exist.

    Args:
        path: Target directory path.

    Returns:
        The same directory path after creation.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path
