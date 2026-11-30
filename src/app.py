import os
import pickle
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import List, Dict
from functools import lru_cache
from datetime import datetime

from .config import TRAIN_DATA_PATH, MODEL_CONFIG_PATH, MODEL_CHECKPOINT_PATH
from .models import TimeSeriesLSTM
from .data import DataManager
from .utils import compute_trend_ratio, determine_status

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Server using device: {device}")

# ===================== MODEL MANAGER =====================

class ModelManager:
    def __init__(self, config_path, checkpoint_path):
        if not os.path.exists(config_path):
            raise RuntimeError(f"Config not found at {config_path}")

        if not os.path.exists(checkpoint_path):
            raise RuntimeError(f"Checkpoint not found at {checkpoint_path}")

        with open(config_path, "rb") as f:
            self.config = pickle.load(f)

        model_type = self.config["model_type"]
        input_size = self.config["input_size"]
        horizon = self.config["forecast_horizon"]

        if model_type == "LSTM":
            self.model = TimeSeriesLSTM(input_size, forecast_horizon=horizon)
        else:
            # You can extend this to support other models if needed
            raise RuntimeError(f"Invalid model_type: {model_type}")

        # Load weights
        # Note: map_location is important if training was on GPU and inference on CPU or vice versa
        state_dict = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(state_dict)
        
        self.model.to(device)
        self.model.eval()

    def predict(self, seq):
        # seq shape: (seq_len, features) -> needs (1, seq_len, features)
        seq_tensor = torch.tensor(seq, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            out = self.model(seq_tensor).cpu().numpy()
            
        out = np.maximum(out, 0)
        return out.reshape(-1)


# ===================== SINGLETONS =====================

@lru_cache()
def get_dm():
    return DataManager(TRAIN_DATA_PATH)


@lru_cache()
def get_mm():
    return ModelManager(MODEL_CONFIG_PATH, MODEL_CHECKPOINT_PATH)


# ===================== SCHEMAS =====================

class PredictionRequest(BaseModel):
    product_id: int = Field(..., gt=0)


class PredictionResponse(BaseModel):
    product_id: int
    trend_ratio: float
    status: str


class BatchRequest(BaseModel):
    product_ids: List[int]


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]
    errors: List[Dict]


# ===================== FASTAPI APP =====================

app = FastAPI(title="Simple Sales Trend API", version="2.0")


@app.get("/")
def root():
    return {"status": "running", "version": "2.0"}


@app.get("/health")
def health(dm=Depends(get_dm), mm=Depends(get_mm)):
    return {
        "status": "healthy",
        "model_loaded": True,
        "data_loaded": True,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/status")
def status():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest, dm=Depends(get_dm), mm=Depends(get_mm)):

    seq_len = mm.config["sequence_length"]
    input_size = mm.config["input_size"]

    seq, baseline = dm.get_recent_sequence(req.product_id, seq_len)

    if seq.shape[1] != input_size:
        raise HTTPException(500, "Input size mismatch")

    preds = mm.predict(seq)
    ratio = compute_trend_ratio(preds, baseline)
    status = determine_status(ratio)

    return PredictionResponse(
        product_id=req.product_id,
        trend_ratio=ratio,
        status=status
    )


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest, dm=Depends(get_dm), mm=Depends(get_mm)):

    predictions = []
    errors = []

    for pid in req.product_ids:
        try:
            res = predict(PredictionRequest(product_id=pid), dm, mm)
            predictions.append(res)
        except HTTPException as e:
            errors.append({"product_id": pid, "error": e.detail})
        except:
            errors.append({"product_id": pid, "error": "internal_error"})

    return BatchResponse(predictions=predictions, errors=errors)
