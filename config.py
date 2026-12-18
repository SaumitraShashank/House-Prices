from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent

# Directories
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"
LOG_DIR = BASE_DIR / "logs"

# Dataset paths
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"

# Model paths
MODEL_PATH = ARTIFACT_DIR / "best_model.pkl"
RESULT_PATH = ARTIFACT_DIR / "model_results.csv"
SUBMISSION_PATH = ARTIFACT_DIR / "submission.csv"

# Target and identifier
TARGET = "SalePrice"
ID_COLUMN = "Id"

# Training configuration
TEST_SIZE = 0.20
RANDOM_STATE = 42
CV = 5