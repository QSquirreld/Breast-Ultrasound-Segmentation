"""SQLite storage for inference history and prediction artifacts."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app import config

DB_FILENAME = "inference_history.sqlite3"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    filename TEXT NOT NULL,
    model_name TEXT NOT NULL,
    threshold REAL NOT NULL,
    input_size INTEGER NOT NULL,
    mask_area_pixels INTEGER NOT NULL,
    mask_area_ratio REAL NOT NULL,
    mean_probability_in_mask REAL NOT NULL,
    inference_time_ms REAL NOT NULL,
    mask_path TEXT NOT NULL,
    overlay_path TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def get_db_path() -> Path:
    """Return the path to the inference history SQLite database."""
    return config.HISTORY_DIR / DB_FILENAME


def init_db() -> Path:
    """
    Create the history directory and predictions table if they do not exist.

    Returns:
        Path to the SQLite database file.
    """
    db_path = get_db_path()
    config.HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(CREATE_TABLE_SQL)
    return db_path


def save_prediction_record(prediction_result: dict) -> int:
    """
    Persist a single inference result to the history table.

    Args:
        prediction_result: Metadata returned by ``run_inference``.

    Returns:
        Database row ID of the saved record.
    """
    db_path = init_db()
    created_at = datetime.now(timezone.utc).isoformat()

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions (
                prediction_id,
                filename,
                model_name,
                threshold,
                input_size,
                mask_area_pixels,
                mask_area_ratio,
                mean_probability_in_mask,
                inference_time_ms,
                mask_path,
                overlay_path,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prediction_result["prediction_id"],
                prediction_result["filename"],
                prediction_result["model_name"],
                prediction_result["threshold"],
                prediction_result["input_size"],
                prediction_result["mask_area_pixels"],
                prediction_result["mask_area_ratio"],
                prediction_result["mean_probability_in_mask"],
                prediction_result["inference_time_ms"],
                prediction_result["mask_path"],
                prediction_result["overlay_path"],
                created_at,
            ),
        )
        return int(cursor.lastrowid)


def _empty_stats() -> dict:
    return {
        "total_predictions": 0,
        "average_inference_time_ms": 0.0,
        "average_mask_area_ratio": 0.0,
        "min_mask_area_ratio": 0.0,
        "max_mask_area_ratio": 0.0,
        "last_prediction_at": None,
    }


def get_prediction_stats() -> dict:
    """
    Read aggregate statistics from stored inference history.

    Returns:
        Dictionary with aggregate inference statistics.
    """
    db_path = get_db_path()
    if not db_path.exists():
        return _empty_stats()

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_predictions,
                AVG(inference_time_ms) AS average_inference_time_ms,
                AVG(mask_area_ratio) AS average_mask_area_ratio,
                MIN(mask_area_ratio) AS min_mask_area_ratio,
                MAX(mask_area_ratio) AS max_mask_area_ratio,
                MAX(created_at) AS last_prediction_at
            FROM predictions
            """
        ).fetchone()

    if row is None or row[0] == 0:
        return _empty_stats()

    return {
        "total_predictions": int(row[0]),
        "average_inference_time_ms": float(row[1] or 0.0),
        "average_mask_area_ratio": float(row[2] or 0.0),
        "min_mask_area_ratio": float(row[3] or 0.0),
        "max_mask_area_ratio": float(row[4] or 0.0),
        "last_prediction_at": row[5],
    }


def _row_to_dict(row: tuple) -> dict:
    return {
        "id": row[0],
        "prediction_id": row[1],
        "filename": row[2],
        "model_name": row[3],
        "threshold": row[4],
        "input_size": row[5],
        "mask_area_pixels": row[6],
        "mask_area_ratio": row[7],
        "mean_probability_in_mask": row[8],
        "inference_time_ms": row[9],
        "mask_path": row[10],
        "overlay_path": row[11],
        "created_at": row[12],
    }


def list_recent_predictions(limit: int = 10) -> list[dict]:
    """
    Return the most recent prediction records ordered by descending row ID.

    Args:
        limit: Maximum number of records to return.

    Returns:
        List of prediction record dictionaries.
    """
    db_path = get_db_path()
    if not db_path.exists():
        return []

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                id,
                prediction_id,
                filename,
                model_name,
                threshold,
                input_size,
                mask_area_pixels,
                mask_area_ratio,
                mean_probability_in_mask,
                inference_time_ms,
                mask_path,
                overlay_path,
                created_at
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [_row_to_dict(row) for row in rows]
