import time
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .config import (
    TRAIN_DATA_PATH, MODEL_CHECKPOINT_PATH, MODEL_CONFIG_PATH,
    FORECAST_HORIZON, SEQUENCE_LENGTH, BATCH_SIZE, CHECKPOINT_PATH
)
from .models import TimeSeriesLSTM, TimeSeriesGRU, TimeSeriesCNNLSTM
from .data import load_data, create_sequences, split_sequences, create_dataloaders
from .utils import eval_model

# ============================================================================
# DEVICE SETUP - FORCED CPU MODE
# ============================================================================

# Force CPU usage (CUDA disabled)
device = torch.device("cpu")

# Disable mixed precision training (CPU mode)
use_amp = False  # AMP disabled for CPU

print(f"\n{'='*70}")
print(f"  DEVICE CONFIGURATION")
print(f"{'='*70}")
print(f"Using device: {device}")
print(f"Mode: CPU ONLY (CUDA disabled)")

if torch.cuda.is_available():
    print(f"Note: CUDA is available but disabled by configuration")
    print(f"Available GPU: {torch.cuda.get_device_name(0)}")
else:
    print(f"CUDA: Not available")

print(f"Mixed precision (AMP): DISABLED (CPU mode)")
print(f"{'='*70}\n")


def log_gpu_memory(epoch=None):
    """Log GPU memory usage statistics"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / (1024**3)  # GB
        reserved = torch.cuda.memory_reserved(0) / (1024**3)  # GB
        max_allocated = torch.cuda.max_memory_allocated(0) / (1024**3)  # GB
        
        prefix = f"Epoch {epoch}" if epoch is not None else "Current"
        print(f"[GPU Memory] {prefix} - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB, Peak: {max_allocated:.2f} GB")

def train_model(model, train_loader, val_loader, epochs=50, resume=True):
    """Train time series model while printing all metrics for Train & Val in each Epoch
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Maximum number of epochs to train
        resume: If True, resume from last checkpoint if available
    """
    
    # Move model to device (GPU or CPU)
    model = model.to(device)
    
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Learning rate scheduler - reduce on plateau for better convergence
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # Initialize GradScaler for mixed precision training (GPU only)
    scaler = torch.cuda.amp.GradScaler() if use_amp else None

    # Initialize training state
    start_epoch = 0
    best_val_loss = float('inf')
    patience = 15
    patience_counter = 0
    
    # Create checkpoint directory if it doesn't exist
    import os
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    
    # Load checkpoint if resuming (RESUME-SAFE: works on CPU or GPU)
    if resume and os.path.exists(CHECKPOINT_PATH):
        print(f"\nResuming training from checkpoint: {CHECKPOINT_PATH}")
        
        # Load checkpoint to the current device (CPU or GPU)
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=device,
            weights_only=False  # IMPORTANT for PyTorch 2.6
        )
        
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        
        # Load GradScaler state if using mixed precision
        if use_amp and scaler is not None and "scaler_state" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state"])
        
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        patience_counter = checkpoint["patience_counter"]
        
        print(f"Resumed from epoch {start_epoch}")
        print(f"Best validation loss so far: {best_val_loss:.4f}")
        print(f"Patience counter: {patience_counter}/{patience}")

    # Helper to compute MSE / RMSE / MAE / R2 on any dataset
    def compute_epoch_metrics(loader, model, loss_fn):
        model.eval()
        losses = []
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for data, label in loader:
                # Move data to device (GPU or CPU)
                data, label = data.to(device), label.to(device)
                
                preds = model(data)           # (B, horizon)
                loss = loss_fn(preds, label)
                losses.append(loss.item())
                
                # Move predictions back to CPU for metrics computation
                all_preds.append(preds.cpu().numpy())
                all_labels.append(label.cpu().numpy())
        
        avg_loss = np.mean(losses)
        y_pred = np.concatenate(all_preds, axis=0)   # (N, horizon)
        y_true = np.concatenate(all_labels, axis=0)  # (N, horizon)
        y_pred_flat = y_pred.reshape(-1)
        y_true_flat = y_true.reshape(-1)
        
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
        mae = mean_absolute_error(y_true_flat, y_pred_flat)
        r2 = r2_score(y_true_flat, y_pred_flat)
        return avg_loss, rmse, mae, r2

    print(f"\nStarting training for {epochs} epochs...")
    if start_epoch > 0:
        print(f"Continuing from epoch {start_epoch + 1}")
    print("=" * 70)

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()

        # ===================== TRAIN (optimization step) =====================
        model.train()
        train_losses_step = []

        for data, label in train_loader:
            # Move data to device (GPU or CPU)
            data, label = data.to(device), label.to(device)
            
            optimizer.zero_grad()
            
            # Mixed precision training (GPU only)
            if use_amp and scaler is not None:
                # Forward pass with autocasting
                with torch.cuda.amp.autocast():
                    preds = model(data)
                    loss = loss_fn(preds, label)
                
                # Backward pass with gradient scaling
                scaler.scale(loss).backward()
                
                # Gradient clipping (unscale first for proper clipping)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # Optimizer step with scaler
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard training (CPU or GPU without mixed precision)
                preds = model(data)
                loss = loss_fn(preds, label)
                loss.backward()
                
                # Gradient clipping for training stability
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                optimizer.step()
            
            train_losses_step.append(loss.item())

            if (len(train_losses_step) % 50 == 0):
                print(f"Epoch {epoch+1}, Step [{len(train_losses_step)}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        # This is the MSE directly from optimization steps (approximate)
        avg_train_loss_step = np.mean(train_losses_step)

        # ===================== METRICS PASS (Train + Val) =====================
        # Train metrics
        train_mse, train_rmse, train_mae, train_r2 = compute_epoch_metrics(
            train_loader, model, loss_fn
        )

        # Val metrics
        val_mse, val_rmse, val_mae, val_r2 = compute_epoch_metrics(
            val_loader, model, loss_fn
        )
        
        # Update learning rate based on validation loss
        scheduler.step(val_mse)

        epoch_time = time.time() - epoch_start

        # Early stopping based on Val MSE
        if val_mse < best_val_loss:
            best_val_loss = val_mse
            patience_counter = 0
            # Save best model (device-agnostic)
            torch.save(model.state_dict(), MODEL_CHECKPOINT_PATH)
            status = "✓ (Best)"
        else:
            patience_counter += 1
            status = ""

        print(
            f"Epoch [{epoch+1:2d}/{epochs}] "
            f"- Train MSE: {train_mse:.4f} "
            f"(step: {avg_train_loss_step:.4f}) "
            f"- Train RMSE: {train_rmse:.4f} "
            f"- Train MAE: {train_mae:.4f} "
            f"- Train R²: {train_r2*100:6.2f}%\n"
            f"                 "
            f"Val   MSE: {val_mse:.4f} "
            f"- Val   RMSE: {val_rmse:.4f} "
            f"- Val   MAE: {val_mae:.4f} "
            f"- Val   R²: {val_r2*100:6.2f}% "
            f"- {epoch_time:.1f}s {status}"
        )
        
        # Log GPU memory usage after each epoch
        if torch.cuda.is_available():
            log_gpu_memory(epoch + 1)
        
        # Save checkpoint after each epoch (RESUME-SAFE: includes device info)
        checkpoint = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter
        }
        
        # Save GradScaler state if using mixed precision
        if use_amp and scaler is not None:
            checkpoint["scaler_state"] = scaler.state_dict()
        
        torch.save(checkpoint, CHECKPOINT_PATH)

        if patience_counter >= patience:
            print(f"\n{'='*70}")
            print(f"Early stopping at epoch {epoch+1}")
            print(f"Best validation loss (MSE): {best_val_loss:.4f}")
            print(f"{'='*70}")
            break

    print("\nLoading best model...")
    # Load best model (device-agnostic)
    model.load_state_dict(torch.load(MODEL_CHECKPOINT_PATH, map_location=device, weights_only=False))

    return model


def save_artifacts(model, input_size, sequence_length, model_type):
    """Save model and configuration"""
    # Model is already saved during training (best checkpoint), but we ensure it's saved here too if needed or config
    # The checkpoint path usage in training saves state_dict. 
    print(f"Model saved to: {MODEL_CHECKPOINT_PATH}")

    config = {
        'input_size': input_size,
        'sequence_length': sequence_length,
        'model_type': model_type,
        'forecast_horizon': FORECAST_HORIZON,
    }
    with open(MODEL_CONFIG_PATH, 'wb') as f:
        pickle.dump(config, f)
    print(f"Config saved to: {MODEL_CONFIG_PATH}")


def main():
    start_time = time.time()

    print("PyTorch Time Series Sales Forecasting (30 days → 7 days)")
    print("=" * 70)

    # Configuration
    USE_SAMPLE = False  # Start with sample for testing
    SAMPLE_FRACTION = 1  # 100% of products
    MODEL_TYPE = 'LSTM'  # Options: 'LSTM', 'GRU', 'CNN_LSTM'

    print(f"\nConfiguration:")
    print(f"  Model Type: {MODEL_TYPE}")
    print(f"  Sequence Length: {SEQUENCE_LENGTH} days")
    print(f"  Forecast Horizon: {FORECAST_HORIZON} days")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Using Sample: {USE_SAMPLE} ({SAMPLE_FRACTION*100 if USE_SAMPLE else 100}%)")

    # Load data
    print("\n1. Loading data...")
    df = load_data(TRAIN_DATA_PATH, sample_fraction=SAMPLE_FRACTION if USE_SAMPLE else None)
    print(f"   Total records: {len(df):,}")

    # Create sequences
    print("\n2. Creating sequences...")
    X, y = create_sequences(df, sequence_length=SEQUENCE_LENGTH,
                            forecast_horizon=FORECAST_HORIZON)
    print(f"   Sequence shape: {X.shape}")  # (N, 30, features)
    print(f"   Target shape: {y.shape}")    # (N, 7)

    # Split data
    print("\n3. Splitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_sequences(X, y)
    print(f"   Training sequences: {len(X_train):,}")
    print(f"   Validation sequences: {len(X_val):,}")
    print(f"   Test sequences: {len(X_test):,}")

    # Create datasets
    print("\n4. Creating PyTorch DataLoaders...")
    # num_workers=0 for Windows compatibility (avoids multiprocessing issues)
    train_loader, val_loader = create_dataloaders(
        X_train, X_val, y_train, y_val, batch_size=BATCH_SIZE, num_workers=0
    )
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Validation batches: {len(val_loader)}")

    # Initialize model
    print("\n5. Initializing model...")
    input_size = X.shape[2]  # Number of features

    if MODEL_TYPE == 'LSTM':
        model = TimeSeriesLSTM(input_size, hidden_size=128, num_layers=2,
                               forecast_horizon=FORECAST_HORIZON)
    elif MODEL_TYPE == 'GRU':
        model = TimeSeriesGRU(input_size, hidden_size=128, num_layers=2,
                               forecast_horizon=FORECAST_HORIZON)
    elif MODEL_TYPE == 'CNN_LSTM':
        model = TimeSeriesCNNLSTM(input_size, hidden_size=128,
                                  forecast_horizon=FORECAST_HORIZON)
    else:
        raise ValueError(f"Unknown model type: {MODEL_TYPE}")

    print(f"   Model: {MODEL_TYPE}")
    print(f"   Input size: {input_size} features")
    print(f"   Sequence length: {SEQUENCE_LENGTH} time steps")
    print(f"   Forecast horizon: {FORECAST_HORIZON} time steps")

    # Train model
    print("\n6. Training model...")
    model = train_model(model, train_loader, val_loader, epochs=10)

    # Save model
    print("\n7. Saving model...")
    save_artifacts(model, input_size, SEQUENCE_LENGTH, MODEL_TYPE)

    # Evaluate
    print("\n8. Model Evaluation:")
    print("=" * 70)
    
    model = model.eval() # Ensure eval mode

    print("\nTraining Set:")
    eval_model(model, X_train, y_train, f"{MODEL_TYPE} (Train)", batch_size=BATCH_SIZE)

    print("\nValidation Set:")
    eval_model(model, X_val, y_val, f"{MODEL_TYPE} (Val)", batch_size=BATCH_SIZE)

    print("\nTest Set:")
    eval_model(model, X_test, y_test, f"{MODEL_TYPE} (Test)", batch_size=BATCH_SIZE)

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"Training complete! Total time: {total_time/60:.1f} minutes")
    print("=" * 70)

if __name__ == "__main__":
    main()
