"""FastAPI application entry point."""

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from app import config
from app.inference import run_inference
from app.model import get_model_info, get_model_singleton
from app.schemas import (
    BatchPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRecord,
    PredictionResponse,
    StatsResponse,
)
from app.storage import get_prediction_stats, list_recent_predictions, save_prediction_record

ALLOWED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

app = FastAPI(
    title="Breast Ultrasound Segmentation API",
    description=(
        "Research prototype for binary semantic segmentation of lesion areas "
        "on breast ultrasound images."
    ),
    version="0.1.0",
)


@app.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Return service status and current inference configuration."""
    return HealthResponse(
        status="ok",
        model_name=config.MODEL_NAME,
        input_size=config.INPUT_SIZE,
        threshold=config.THRESHOLD,
        postprocessing_enabled=config.POSTPROCESSING_ENABLED,
    )


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """Return model metadata and verify checkpoint loading."""
    get_model_singleton()
    return ModelInfoResponse(**get_model_info())


def _is_valid_image_upload(content_type: str | None, filename: str | None) -> bool:
    """Return True when the upload looks like a supported image file."""
    if content_type and content_type.startswith("image/"):
        return True
    if filename:
        return Path(filename).suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    return False


async def _predict_upload_file(file: UploadFile) -> PredictionResponse:
    """Validate upload, run inference, persist result, and return API response."""
    if not _is_valid_image_upload(file.content_type, file.filename):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Upload a PNG, JPG, JPEG, or BMP image.",
        )

    upload_suffix = Path(file.filename or "upload.png").suffix.lower()
    if upload_suffix not in ALLOWED_IMAGE_EXTENSIONS:
        upload_suffix = ".png"

    temp_path: Path | None = None
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=upload_suffix) as tmp:
            tmp.write(content)
            temp_path = Path(tmp.name)

        result = run_inference(temp_path)
        database_id = save_prediction_record(result)
        return PredictionResponse(database_id=database_id, **result)
    except HTTPException:
        raise
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid image file")
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed")
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Run segmentation inference on a single uploaded ultrasound image."""
    return await _predict_upload_file(file)


@app.post("/batch_predict", response_model=BatchPredictionResponse)
async def batch_predict(
    files: list[UploadFile] = File(...),
) -> BatchPredictionResponse:
    """Run segmentation inference on multiple uploaded ultrasound images."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    predictions = [await _predict_upload_file(file) for file in files]

    return BatchPredictionResponse(
        predictions=predictions,
        total_files=len(files),
        successful_predictions=len(predictions),
    )


@app.get("/stats", response_model=StatsResponse)
def stats(limit: int = 10) -> StatsResponse:
    """Return aggregate inference statistics and recent prediction records."""
    clamped_limit = max(1, min(limit, 50))
    stats_data = get_prediction_stats()
    recent = list_recent_predictions(limit=clamped_limit)
    return StatsResponse(
        **stats_data,
        recent_predictions=[PredictionRecord(**record) for record in recent],
    )
