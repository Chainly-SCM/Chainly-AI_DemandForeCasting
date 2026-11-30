import numpy as np
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def compute_trend_ratio(pred, baseline):
    if baseline <= 0:
        baseline = 1e-6

    weights = np.array([0.3, 0.25, 0.2, 0.1, 0.075, 0.05, 0.025], dtype=np.float32)
    weights = weights[:len(pred)]
    weights = weights / weights.sum()

    future = float(np.sum(pred * weights))
    ratio = np.log(future / baseline)
    return float(np.tanh(ratio))


def determine_status(r):
    if r > 0.3:
        return "strongly_increasing"
    if r > 0.05:
        return "increasing"
    if r < -0.3:
        return "strongly_decreasing"
    if r < -0.05:
        return "decreasing"
    return "stable"


def eval_model(model, X, y, name="Model", batch_size=256):
    """Evaluate time series multi-step model (7-day forecast)."""
    model.eval() # Set to eval mode

    all_preds = []
    n = len(X)
    
    device = next(model.parameters()).device

    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch_X = X[i:i + batch_size]
            batch_tensor = torch.tensor(batch_X, dtype=torch.float32).to(device)
            preds = model(batch_tensor)        # (B, horizon)
            all_preds.append(preds.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)  # (N, horizon)

    # Flatten to compute metrics for each point in the 7 days
    y_true_flat = y.reshape(-1)
    y_pred_flat = preds.reshape(-1)

    rmse = np.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    r2 = r2_score(y_true_flat, y_pred_flat)

    print(f"{name:25s} -> RMSE: {rmse:8.3f}, MAE: {mae:8.3f}, R²: {r2*100:6.2f}%")
    return preds
