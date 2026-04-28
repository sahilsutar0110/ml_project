from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

ROOT        = Path(__file__).parent.parent
DATA_RAW    = ROOT / "data" / "raw"
DATA_PROC   = ROOT / "data" / "processed"
MODEL_DIR   = ROOT / "models"

MODEL_NAME          = os.getenv("MODEL_NAME", "iris_classifier")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
API_HOST            = os.getenv("API_HOST", "0.0.0.0")
API_PORT            = int(os.getenv("API_PORT", 8000))