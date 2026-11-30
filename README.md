<p align="center">
  <img src="assets/Chainly.png" alt="Chainly Logo" width="180"/>
</p>

<br>
<h1 align="center">Chainly - Demand Forecasting</h1>

A comprehensive deep learning system for time series demand forecasting using PyTorch. This project provides both model training capabilities with LSTM/GRU/CNN-LSTM architectures and a production-ready FastAPI for making multi-step sales predictions.

---

## 🚀 Features

- **Deep Learning Models**: Supports LSTM, GRU, and CNN-LSTM architectures for time series forecasting
- **Multi-Step Forecasting**: Predicts 7-day demand horizon
- **Sequence-Based Learning**: Uses 30-day historical sequences for predictions
- **RESTful API**: FastAPI-based API with health checks and batch prediction support
- **Docker Support**: Containerized deployment ready for cloud platforms
- **Training Checkpoints**: Resume training from last saved checkpoint
- **CPU/GPU Support**: Automatic device detection with configurable training
- **Model Persistence**: Saves trained models and configurations for deployment

## 🏗️ Project Structure

```
DevIgnite-Demad-Forecasting/
├── src/
│   ├── app.py              # FastAPI application
│   ├── train.py            # Model training script
│   ├── models.py           # PyTorch model definitions (LSTM, GRU, CNN-LSTM)
│   ├── data.py             # Data processing and DataLoader
│   ├── utils.py            # Utility functions for inference
│   └── config.py           # Configuration settings
├── artifacts/
│   ├── best_model_7d.ckpt  # Trained Model Checkpoint
│   ├── model_config.pkl    # Model configuration
│   └── checkpoints/        # Training checkpoints
├── data/
│   ├── cleaned_train_df.csv # Training Data
│   └── sample_data.csv      # Sample Database
├── notebooks/              # Jupyter notebooks for EDA
├── scripts/                # Utility scripts
├── assets/                 # Project assets and images
├── Dockerfile              # Docker configuration
├── requirements.txt        # Python dependencies
├── run_app.py              # Application entry point
├── run_train.py            # Training entry point
├── verify_training.py      # Training verification script
└── README.md               # This file
```

---

## 🧠 Model Architectures

### LSTM (Long Short-Term Memory)
- 2-layer LSTM with 128 hidden units
- Dropout regularization (0.2)
- Dense layers: 128 → 64 → 32 → 7 (forecast horizon)

### GRU (Gated Recurrent Unit)
- 2-layer GRU with 128 hidden units
- Dropout regularization (0.2)
- Dense layers: 128 → 64 → 32 → 7

### CNN-LSTM Hybrid
- 1D CNN feature extraction (64 → 128 channels)
- Single-layer LSTM (128 hidden units)
- Dense layers: 128 → 64 → 7

---

## 📈 Model Training

### Configuration
- **Sequence Length**: 30 days
- **Forecast Horizon**: 7 days
- **Batch Size**: 512
- **Default Model**: LSTM
- **Device**: Auto-detected (CPU/GPU)

### Training Process

1. **Data Preparation**
   - Load and normalize training data
   - Create sequences of 30 days
   - Split into train/validation/test sets

2. **Model Training**
   - Adam optimizer with learning rate scheduling
   - MSE loss function
   - Early stopping based on validation loss
   - Checkpoint saving after each epoch

3. **Training Script**
```bash
python run_train.py
```

### Resume Training
The training script automatically resumes from the last checkpoint if available:
- Restores model weights, optimizer state, and scheduler
- Continues from the last completed epoch
- Preserves best validation loss

---

## � API Endpoints

### Core Endpoints

**`POST /predict`** - Single product trend prediction

Request:
```json
{
  "product_id": 12345
}
```

Response:
```json
{
  "product_id": 12345,
  "trend_ratio": 1.15,
  "status": "increasing"
}
```

**`POST /predict-batch`** - Batch predictions

Request:
```json
{
  "product_ids": [12345, 67890, 11111]
}
```

Response:
```json
{
  "predictions": [
    {"product_id": 12345, "trend_ratio": 1.15, "status": "increasing"},
    {"product_id": 67890, "trend_ratio": 0.95, "status": "decreasing"}
  ],
  "errors": []
}
```

### Utility Endpoints

* **`GET /`** - API version and status
* **`GET /health`** - Health check with model and data status
* **`GET /status`** - System status with timestamp

---

## 🐳 Deployment

### Docker Deployment

#### Build and Run Locally

```bash
# Build image
docker build -t demand-forecasting-api .

# Run container
docker run -p 5000:5000 demand-forecasting-api

# Run with volume mounting for artifacts
docker run -p 5000:5000 -v $(pwd)/artifacts:/Deployment/artifacts demand-forecasting-api
```

#### Azure Container Deployment

##### 1. Push the Image into Azure Container Registry
```bash
az acr login --name <registry-name>
docker tag demand-forecasting-api <registry-name>.azurecr.io/demand-forecasting:latest
docker push <registry-name>.azurecr.io/demand-forecasting:latest
```

##### 2. Create Container App on Azure for running the Image
```bash
az containerapp create \
  --name demand-forecasting \
  --resource-group <resource-group> \
  --image <registry-name>.azurecr.io/demand-forecasting:latest \
  --target-port 5000 \
  --ingress external
```

##### 3. Select The Consumption Plan For Cost Optimization

### Cloud Architecture Diagram
![Demo](./assets/Demand%20Forecasting.gif)

---

## �️ Installation

### Prerequisites

* Python 3.9+
* PyTorch
* Docker (optional)

### Local Installation

1. **Clone the repository**

```bash
git clone https://github.com/Mennah-Elsheikh/DevIgnite-Demad-Forecasting.git
cd DevIgnite-Demad-Forecasting
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Train the model** (optional)

```bash
python run_train.py
```

4. **Run the API**

```bash
python run_app.py
```

The API will be available at `http://localhost:5000`

---

## 📦 Dependencies

- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **scikit-learn** - Data preprocessing and metrics
- **torch** - Deep learning framework
- **fastapi** - Web API framework
- **uvicorn** - ASGI server
- **pydantic** - Data validation

---

## 🔧 Configuration

Edit `src/config.py` to customize:

```python
# Model Config
FORECAST_HORIZON = 7      # Days to forecast
SEQUENCE_LENGTH = 30      # Historical days to use
BATCH_SIZE = 512          # Training batch size

# Paths
TRAIN_DATA_PATH = "data/cleaned_train_df.csv"
MODEL_CHECKPOINT_PATH = "artifacts/best_model_7d.ckpt"
```

---

## 📊 Model Evaluation

The LSTM model was trained for 10 epochs with the following performance metrics:

| Dataset      | RMSE  | MAE   | R²      |
|--------------|-------|-------|---------|  
| Training     | 0.571 | 0.340 | 86.63%  |
| Validation   | 0.573 | 0.340 | 91.18%  |
| Test         | 0.574 | 0.345 | 89.70%  |

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

---

## 📄 License

This project is part of the Chainly initiative.

---

<p align="center">
  <img src="assets/Logo.png" alt="Chainly Logo" width="180"/>
</p>
