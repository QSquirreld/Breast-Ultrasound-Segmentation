"""Pydantic schemas for API request and response models."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Response schema for the service health check endpoint."""

    status: str = Field(..., description="Service status indicator.")
    model_name: str = Field(..., description="Name of the segmentation model.")
    input_size: int = Field(..., description="Model input spatial size in pixels.")
    threshold: float = Field(..., description="Binary mask threshold.")
    postprocessing_enabled: bool = Field(
        ...,
        description="Whether postprocessing is enabled in the inference pipeline.",
    )


class ModelInfoResponse(BaseModel):
    """Response schema for the model metadata endpoint."""

    model_name: str = Field(..., description="Name of the segmentation model.")
    architecture: str = Field(..., description="Segmentation model architecture.")
    encoder_name: str = Field(..., description="Name of the encoder backbone.")
    checkpoint_path: str = Field(..., description="Path to the model checkpoint.")
    checkpoint_exists: bool = Field(
        ...,
        description="Whether the configured checkpoint file exists on disk.",
    )
    device: str = Field(..., description="Runtime device used for inference.")
    input_size: int = Field(..., description="Model input spatial size in pixels.")
    threshold: float = Field(..., description="Binary mask threshold.")
    postprocessing_enabled: bool = Field(
        ...,
        description="Whether postprocessing is enabled in the inference pipeline.",
    )


class PredictionResponse(BaseModel):
    """Response schema for a single-image prediction request."""

    database_id: int = Field(..., description="SQLite row ID of the saved record.")
    prediction_id: str = Field(..., description="Unique prediction identifier.")
    filename: str = Field(..., description="Original uploaded filename.")
    model_name: str = Field(..., description="Name of the segmentation model.")
    threshold: float = Field(..., description="Binary mask threshold.")
    input_size: int = Field(..., description="Model input spatial size in pixels.")
    mask_area_pixels: int = Field(..., description="Number of foreground mask pixels.")
    mask_area_ratio: float = Field(
        ...,
        description="Ratio of foreground mask pixels to total image pixels.",
    )
    mean_probability_in_mask: float = Field(
        ...,
        description="Mean sigmoid probability inside the predicted mask.",
    )
    inference_time_ms: float = Field(
        ...,
        description="Model forward pass duration in milliseconds.",
    )
    mask_path: str = Field(..., description="Path to the saved binary mask PNG.")
    overlay_path: str = Field(..., description="Path to the saved overlay PNG.")


class BatchPredictionResponse(BaseModel):
    """Response schema for a batch prediction request."""

    predictions: list[PredictionResponse]
    total_files: int
    successful_predictions: int


class PredictionRecord(BaseModel):
    """Stored prediction record from inference history."""

    id: int
    prediction_id: str
    filename: str
    model_name: str
    threshold: float
    input_size: int
    mask_area_pixels: int
    mask_area_ratio: float
    mean_probability_in_mask: float
    inference_time_ms: float
    mask_path: str
    overlay_path: str
    created_at: str


class StatsResponse(BaseModel):
    """Response schema for aggregate inference statistics."""

    total_predictions: int
    average_inference_time_ms: float
    average_mask_area_ratio: float
    min_mask_area_ratio: float
    max_mask_area_ratio: float
    last_prediction_at: str | None
    recent_predictions: list[PredictionRecord]
