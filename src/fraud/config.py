"""Central place for paths and settings, so every script agrees on them."""
import os
from pathlib import Path

# Project root. Defaults to the repo folder; Docker sets FRAUD_HOME=/app because the
# package is installed into site-packages there, far from models/ and reports/.
ROOT = Path(os.environ.get("FRAUD_HOME", Path(__file__).resolve().parents[2]))
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_DATA = DATA_DIR / "creditcard.parquet"
MODEL_PATH = MODELS_DIR / "model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
# 50 test-set transactions the model never saw, for the demo and the tests.
SAMPLES_PATH = MODELS_DIR / "sample_transactions.parquet"

# Feature columns: V1..V28 (anonymised PCA components from the bank) + Amount.
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"  # 1 = fraud, 0 = legitimate

RANDOM_STATE = 42
