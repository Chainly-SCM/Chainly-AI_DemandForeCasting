import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

# Data Paths
TRAIN_DATA_PATH = os.path.join(DATA_DIR, "cleaned_train_df.csv")
SAMPLE_DATA_PATH = os.path.join(DATA_DIR, "sample_data.csv")

# Artifact Paths
MODEL_CHECKPOINT_PATH = os.path.join(ARTIFACTS_DIR, "best_model_7d.ckpt")
MODEL_CONFIG_PATH = os.path.join(ARTIFACTS_DIR, "model_config.pkl")
CHECKPOINT_PATH = os.path.join(ARTIFACTS_DIR, "checkpoints", "last_checkpoint.pth")

# Model Config
FORECAST_HORIZON = 7
SEQUENCE_LENGTH = 30
BATCH_SIZE = 512
