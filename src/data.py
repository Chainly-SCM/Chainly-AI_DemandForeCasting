import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .config import TRAIN_DATA_PATH

# ===================== TRAINING DATA UTILS =====================

def load_data(path=TRAIN_DATA_PATH, sample_fraction=None):
    """Load the dataset from excel file with optional sampling"""
    print(f"   Reading csv file from {path}...")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found at {path}")
        
    df = pd.read_csv(path)

    # Handle NaN values in lag/rolling columns
    lag_cols = ["lag_1", "lag_7", "lag_30", "rolling_7", "rolling_30"]
    print("\n[ CLEAN ] Filling NaN in lag/rolling features with 0...")
    for col in lag_cols:
        if col in df.columns:
            n_before = df[col].isna().sum()
            df[col] = df[col].fillna(0.0)
            n_after = df[col].isna().sum()
            # print(f"   {col}: {n_before} NaN → {n_after} NaN")

    if sample_fraction and sample_fraction < 1.0:
        print(f"\n   Sampling {sample_fraction*100}% of data...")
        # Sample by product to maintain time series structure
        products = df['product_id'].unique()
        n_products = int(len(products) * sample_fraction)
        sampled_products = np.random.choice(products, n_products, replace=False)
        df = df[df['product_id'].isin(sampled_products)]

    return df


def create_sequences(df, sequence_length=30, forecast_horizon=7):
    """
    Create sequences for multi-step time series forecasting.
    Input:  sequence_length days history
    Output: forecast_horizon days ahead (multi-step).
    """
    print(f"   Creating sequences (window={sequence_length} days, horizon={forecast_horizon} days)...")

    # Sort by store, product, and date
    df = df.sort_values(['store_id', 'product_id', 'dt'])

    sequences = []
    targets = []

    # Select columns to be used as features for the model
    feature_cols = [col for col in df.columns
                    if col not in ['dt', 'target_for_forecast', 'store_id', 'product_id']]
    print(f"   Using {len(feature_cols)} feature columns")

    # Group by store and product
    for (store_id, product_id), group in df.groupby(['store_id', 'product_id']):
        group = group.reset_index(drop=True)

        min_len = sequence_length + forecast_horizon
        if len(group) < min_len:
            continue

        feats = group[feature_cols].values.astype(np.float32)
        target = group['target_for_forecast'].values.astype(np.float32)

        # 30 days history -> 7 days future
        for i in range(len(group) - min_len + 1):
            seq = feats[i:i + sequence_length]  # shape: (sequence_length, features)
            y_val = target[i + sequence_length: i + sequence_length + forecast_horizon]  # shape: (forecast_horizon,)
            sequences.append(seq)
            targets.append(y_val)

    X = np.array(sequences, dtype=np.float32)  # (N, seq_len, features)
    y = np.array(targets, dtype=np.float32)    # (N, horizon)

    print(f"   Created {len(X):,} sequences")

    # Ensure no NaN/Inf values in sequences and targets
    print("\n[ CHECK ] Checking NaN/Inf in sequences...")
    mask_good = np.isfinite(X).all(axis=(1, 2)) & np.isfinite(y).all(axis=1)
    bad = (~mask_good).sum()
    if bad > 0:
        print(f"[ CLEAN ] Found {bad} bad sequences with NaN/Inf → removing them")
        X = X[mask_good]
        y = y[mask_good]
    else:
        print("[ OK ] No NaN/Inf in X or y")

    print(f"   Final sequences after clean: {len(X):,}")
    return X, y


def split_sequences(X, y, train_size=0.7, val_size=0.15):
    """Split sequences into train/val/test sets"""
    n = len(X)
    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))

    X_train, y_train = X[:train_end], y[:train_end]
    X_val, y_val = X[train_end:val_end], y[train_end:val_end]
    X_test, y_test = X[val_end:], y[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test


def create_dataloaders(X_train, X_val, y_train, y_val, batch_size=256, num_workers=0):
    """Create PyTorch DataLoaders for sequences (CPU mode)
    
    Args:
        X_train, X_val: Training and validation features
        y_train, y_val: Training and validation targets
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading (0 for Windows compatibility)
    """
    
    train_dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_dataset = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    
    # CPU mode: pin_memory disabled
    # num_workers > 0 enables parallel data loading (set to 0 on Windows to avoid issues)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        pin_memory=False,  # Disabled for CPU mode
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        pin_memory=False,  # Disabled for CPU mode
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return train_loader, val_loader


# ===================== INFERENCE DATA MANAGER =====================

class DataManager:
    def __init__(self, path: str):
        if not os.path.exists(path):
            raise RuntimeError(f"Data file not found: {path}")

        df = pd.read_csv(path)

        req_cols = ["product_id", "dt", "target_for_forecast"]
        for c in req_cols:
            if c not in df.columns:
                raise RuntimeError(f"Missing column: {c}")

        df["dt"] = pd.to_datetime(df["dt"])
        df = df.sort_values(["product_id", "dt"])

        self.feature_cols = [
            c for c in df.columns
            if c not in ["product_id", "dt", "target_for_forecast", "store_id"]
        ]

        self.product_index = {
            pid: g.copy()
            for pid, g in df.groupby("product_id")
        }

    def get_recent_sequence(self, product_id: int, seq_len: int):
        if product_id not in self.product_index:
            raise ValueError("Product not found")

        dfp = self.product_index[product_id]

        if len(dfp) < seq_len:
            seq = dfp[self.feature_cols].values.astype(np.float32)
            pad_len = seq_len - len(dfp)
            pad = np.tile(seq.mean(axis=0), (pad_len, 1))
            seq = np.vstack([pad, seq])
        else:
            seq = dfp.tail(seq_len)[self.feature_cols].values.astype(np.float32)

        baseline = float(dfp["target_for_forecast"].iloc[-1])
        return seq, baseline
