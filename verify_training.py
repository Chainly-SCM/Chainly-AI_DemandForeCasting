
import sys
import os
import torch
import numpy as np
from src.app import ModelManager
from src.config import MODEL_CONFIG_PATH, MODEL_CHECKPOINT_PATH

def test_model():
    print("Testing model loading...")
    if not os.path.exists(MODEL_CHECKPOINT_PATH):
        print(f"Checkpoint not found at {MODEL_CHECKPOINT_PATH}")
        return

    try:
        # Config not saved yet, so we manually specify params matching train.py
        input_size = 22 # From logs
        hidden_size = 128
        num_layers = 2
        forecast_horizon = 7
        
        from src.models import TimeSeriesLSTM
        model = TimeSeriesLSTM(input_size, hidden_size, num_layers, forecast_horizon)
        
        print("Model instantiated.")
        
        if os.path.exists(MODEL_CHECKPOINT_PATH):
            state_dict = torch.load(MODEL_CHECKPOINT_PATH, map_location="cpu")
            model.load_state_dict(state_dict)
            print("Checkpoint loaded successfully.")
        else:
            print("Checkpoint not found!")
            return

        model.eval()
        
        # Create dummy sequence
        seq_len = 30 # Default
        dummy_seq = torch.randn(1, seq_len, input_size)
        
        print(f"Running prediction on dummy sequence shape {dummy_seq.shape}...")
        with torch.no_grad():
            pred = model(dummy_seq)
        
        pred = pred.numpy().flatten()
        print(f"Prediction result: {pred}")
        print(f"Prediction shape: {pred.shape}")
        
        if pred.shape[0] == 7:
            print("SUCCESS: Output shape matches forecast horizon (7 days).")
        else:
            print(f"FAILURE: Output shape {pred.shape} mismatch.")
            
    except Exception as e:
        print(f"ERROR during verification: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_model()
