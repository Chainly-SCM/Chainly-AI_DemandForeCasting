# Import required libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import pickle

# Load and prepare data
def load_data():
    """Load the dataset from CSV file"""
    df = pd.read_csv("train_cleaned.csv")
    X = df.drop(columns=["target_for_forecast", "dt"])
    y = df["target_for_forecast"]
    dates = pd.to_datetime(df["dt"])
    return X, y, dates

# Time-based split of data
def split_data(X, y, dates, train_size=0.7, val_size=0.15, test_size=0.15):
    """Split data into train/val/test sets based on chronological order"""
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Splits must sum to 1"

    # Sort by dates to ensure chronological order
    sorted_idx = np.argsort(dates.values)
    X, y = X.iloc[sorted_idx], y.iloc[sorted_idx]

    n = len(X)
    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))

    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test

# Scale features
def scale_features(X_train, X_val, X_test):
    """Apply MinMax scaling to features"""
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

# Create LightGBM datasets
def create_lgb_datasets(X_train_scaled, X_val_scaled, y_train, y_val):
    """Create LightGBM dataset objects"""
    lgb_train = lgb.Dataset(X_train_scaled, y_train)
    lgb_val = lgb.Dataset(X_val_scaled, y_val, reference=lgb_train)

    return lgb_train, lgb_val

# Define model parameters
def get_lgb_params():
    """Define LightGBM hyperparameters"""
    params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
    }
    return params

# Train LightGBM model
def train_model(params, lgb_train, lgb_val):
    """Train LightGBM model with early stopping"""
    model = lgb.train(
        params,
        lgb_train,
        valid_sets=[lgb_train, lgb_val],
        num_boost_round=1000,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=100)
        ]
    )
    return model

# Save model and scaler
def save_model_and_scaler(model, scaler, model_file="best_model.txt", scaler_file="scaler.pkl"):
    """Save trained LightGBM model and scaler to files"""
    # Save LightGBM model
    model.save_model(model_file)
    print(f"Model saved to: {model_file}")

    # Save scaler using pickle
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved to: {scaler_file}")

# Evaluate model performance
def eval_model(model, X, y, name="Model"):
    """Evaluate model and print metrics"""
    preds = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, preds))
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)

    print(f"{name} -> RMSE: {rmse:.3f}, MAE: {mae:.3f}, R2: {r2*100:.2f}%")
    return preds

# Main execution
if __name__ == "__main__":
    # Load data
    X, y, dates = load_data()

    # Split data into train/val/test chronologically
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y, dates)

    # Scale features
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_val, X_test
    )

    # Create LightGBM datasets
    lgb_train, lgb_val = create_lgb_datasets(
        X_train_scaled, X_val_scaled, y_train, y_val
    )

    # Get model parameters
    params = get_lgb_params()

    # Train model
    print("Training LightGBM model...")
    model_lgb = train_model(params, lgb_train, lgb_val)

    # Save trained model and scaler
    print("\nSaving model and scaler...")
    save_model_and_scaler(model_lgb, scaler)

    # Evaluate model
    print("\nModel Evaluation:")
    print("=" * 50)

    print("Training Set Performance:")
    eval_model(model_lgb, X_train_scaled, y_train, "LightGBM (Train)")

    print("\nValidation Set Performance:")
    eval_model(model_lgb, X_val_scaled, y_val, "LightGBM (Validation)")

    print("\nTest Set Performance:")
    eval_model(model_lgb, X_test_scaled, y_test, "LightGBM (Test)")