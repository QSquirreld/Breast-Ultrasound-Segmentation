"""Tests for SQLite inference history storage."""

from pathlib import Path

import pytest

from app import config
from app.storage import (
    get_db_path,
    get_prediction_stats,
    init_db,
    list_recent_predictions,
    save_prediction_record,
)


@pytest.fixture
def history_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect history storage to a temporary directory for isolated tests."""
    history = tmp_path / "history"
    monkeypatch.setattr(config, "HISTORY_DIR", history)
    return history


def _sample_prediction_result(**overrides: object) -> dict:
    result = {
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
    }
    result.update(overrides)
    return result


def test_init_db_creates_file(history_dir: Path) -> None:
    """Database initialization should create the history directory and SQLite file."""
    db_path = init_db()

    assert db_path == history_dir / "inference_history.sqlite3"
    assert history_dir.is_dir()
    assert db_path.is_file()


def test_save_prediction_record(history_dir: Path) -> None:
    """Saving a prediction should persist a row and return its database ID."""
    row_id = save_prediction_record(_sample_prediction_result())

    assert row_id == 1
    assert get_db_path().is_file()


def test_get_prediction_stats(history_dir: Path) -> None:
    """Aggregate statistics should reflect all stored prediction records."""
    save_prediction_record(
        _sample_prediction_result(
            mask_area_ratio=0.1,
            inference_time_ms=10.0,
        )
    )
    save_prediction_record(
        _sample_prediction_result(
            prediction_id="pred-002",
            mask_area_ratio=0.2,
            inference_time_ms=20.0,
        )
    )

    stats = get_prediction_stats()

    assert stats["total_predictions"] == 2
    assert stats["average_inference_time_ms"] == pytest.approx(15.0)
    assert stats["average_mask_area_ratio"] == pytest.approx(0.15)
    assert stats["min_mask_area_ratio"] == 0.1
    assert stats["max_mask_area_ratio"] == 0.2
    assert stats["last_prediction_at"] is not None


def test_get_prediction_stats_empty(history_dir: Path) -> None:
    """Empty history should return zeroed aggregates and no last prediction timestamp."""
    stats = get_prediction_stats()

    assert stats == {
        "total_predictions": 0,
        "average_inference_time_ms": 0.0,
        "average_mask_area_ratio": 0.0,
        "min_mask_area_ratio": 0.0,
        "max_mask_area_ratio": 0.0,
        "last_prediction_at": None,
    }


def test_list_recent_predictions(history_dir: Path) -> None:
    """Recent predictions should be ordered by descending database row ID."""
    save_prediction_record(_sample_prediction_result(prediction_id="pred-001"))
    save_prediction_record(_sample_prediction_result(prediction_id="pred-002"))

    recent = list_recent_predictions(limit=1)

    assert len(recent) == 1
    assert recent[0]["prediction_id"] == "pred-002"
    assert recent[0]["id"] == 2
