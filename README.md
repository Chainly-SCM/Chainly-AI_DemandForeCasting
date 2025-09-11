# DevIgnite-AI Demand Forecasting

A production-ready demand forecasting solution leveraging machine learning and time series analysis. This project provides a FastAPI-based web service for real-time and batch sales demand predictions, supporting various data sources.

## Features

- **API Service**: FastAPI app for real-time and batch demand forecasting.
- **Model**: LightGBM regression model with MinMaxScaler for feature scaling.
- **Data Sources**: Supports SQLite, MySQL, PostgreSQL, CSV, Excel, and MongoDB.
- **Prediction Types**: Predict demand for a single product or in batch.
- **Extensible**: Easily extendable for new data sources or machine learning models.

## Project Structure

- `app.py` — FastAPI app and API endpoints.
- `model.py` — Model training, evaluation, and utility functions.
- `EDA_Demand_Forecasting.ipynb` — Exploratory data analysis notebook (EDA).
- `requirements.txt` — Python dependencies.
- `best_model.pkl`, `scaler.pkl` — Trained model and scaler artifacts.

## Setup

1. **Clone the repository**  
	 ```powershell
	 git clone <repo-url>
	 cd DevIgnite-AI_DemandForeCasting
	 ```

2. **Install dependencies**  
	 ```powershell
	 pip install -r requirements.txt
	 ```

3. **Run the API server**  
	 ```powershell
	 uvicorn app:app --reload
	 ```

## API Usage

- **Single Prediction**  
	`POST /predict`  
	```json
	{
		"product_id": 123
	}
	```

- **Batch Prediction**  
	`POST /batch_predict`  
	```json
	{
		"product_ids": [123, 456, 789]
	}
	```

## Model Training

- See `model.py` for data loading, preprocessing, and model training scripts.
- Artifacts (`best_model.pkl`, `scaler.pkl`) are used by the API for inference.

## Exploratory Data Analysis

- The notebook `EDA_Demand_Forecasting.ipynb` contains data exploration, feature engineering steps and helps refine the model’s performance.

## Requirements

- Python 3.8+
- See `requirements.txt` for all dependencies.