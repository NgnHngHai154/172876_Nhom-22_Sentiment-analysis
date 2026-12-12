"""Cấu hình dùng chung cho toàn dự án Phát hiện phàn nàn (ViOCD)."""
from pathlib import Path
import random
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
BEST_PIPELINE_PATH = MODEL_DIR / "best_pipeline.joblib"
META_PATH = MODEL_DIR / "model_meta.json"
REPORT_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
RESOURCES_DIR = PROJECT_ROOT / "resources"

RANDOM_STATE = 42
LABEL_NAMES = {0: "không phàn nàn", 1: "phàn nàn"}


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Cố định seed cho random và numpy để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
