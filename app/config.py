"""Application configuration and project paths."""

from pathlib import Path

MODEL_NAME = "unet_resnet34"
INPUT_SIZE = 384
THRESHOLD = 0.5
POSTPROCESSING_ENABLED = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
HISTORY_DIR = OUTPUTS_DIR / "history"
FINAL_MODEL_DIR = MODELS_DIR / MODEL_NAME

CHECKPOINT_NAME = "model_state_dict.pth"
FINAL_CHECKPOINT_PATH = FINAL_MODEL_DIR / CHECKPOINT_NAME

ARCHITECTURE = "Unet"
ENCODER_NAME = "resnet34"
ENCODER_WEIGHTS = None
IN_CHANNELS = 3
CLASSES = 1
