from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
import sqlite3
import lightgbm as lgb
import pickle
import joblib
from datetime import datetime, timedelta
import os
from sqlalchemy import create_engine
import pymongo
import json
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# Check for optional dependencies
try:
    import sklearn
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available. Some features may not work.")

app = FastAPI(title="Sales Forecasting API", version="1.0.0")

# Pydantic Models
class PredictionRequest(BaseModel):
    product_id: int

class BatchPredictionRequest(BaseModel):
    product_ids: List[int]

class PredictionResponse(BaseModel):
    product_id: int
    predicted_change_percentage: float  # Changed from predicted_sales
    prediction_date: str

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    successful_predictions: int
    failed_predictions: int
    errors: Optional[List[dict]] = None

class DatabaseManager:
    def __init__(self, db_config):
        self.db_type = db_config.get('type', 'sqlite')
        self.config = db_config
    
    def get_max_date_for_product(self, product_id: int):
        """Get the maximum date available for a specific product"""
        if self.db_type == 'sqlite':
            return self._get_sqlite_max_date(product_id)
        elif self.db_type == 'mysql':
            return self._get_mysql_max_date(product_id)
        elif self.db_type == 'postgresql':
            return self._get_postgresql_max_date(product_id)
        elif self.db_type == 'csv':
            return self._get_csv_max_date(product_id)
        elif self.db_type == 'excel':
            return self._get_excel_max_date(product_id)
        elif self.db_type == 'mongodb':
            return self._get_mongodb_max_date(product_id)
        else:
            raise ValueError(f"Unsupported database type: {self.db_type}")
    
    def _get_sqlite_max_date(self, product_id):
        conn = sqlite3.connect(self.config['path'])
        query = "SELECT MAX(dt) FROM sales_data WHERE product_id = ?"
        cursor = conn.execute(query, [product_id])
        max_date = cursor.fetchone()[0]
        conn.close()
        return datetime.strptime(max_date, '%Y-%m-%d') if max_date else None
    
    def _get_mysql_max_date(self, product_id):
        engine = create_engine(f"mysql+pymysql://{self.config['user']}:{self.config['password']}@{self.config['host']}:{self.config['port']}/{self.config['database']}")
        query = "SELECT MAX(dt) FROM sales_data WHERE product_id = %s"
        result = pd.read_sql_query(query, engine, params=[product_id])
        max_date = result.iloc[0, 0]
        return pd.to_datetime(max_date).to_pydatetime() if pd.notna(max_date) else None
    
    def _get_postgresql_max_date(self, product_id):
        engine = create_engine(f"postgresql://{self.config['user']}:{self.config['password']}@{self.config['host']}:{self.config['port']}/{self.config['database']}")
        query = "SELECT MAX(dt) FROM sales_data WHERE product_id = %s"
        result = pd.read_sql_query(query, engine, params=[product_id])
        max_date = result.iloc[0, 0]
        return pd.to_datetime(max_date).to_pydatetime() if pd.notna(max_date) else None
    
    def _get_csv_max_date(self, product_id):
        df = pd.read_csv(self.config['path'])
        df['dt'] = pd.to_datetime(df['dt'])
        product_data = df[df['product_id'] == product_id]
        if product_data.empty:
            return None
        return product_data['dt'].max().to_pydatetime()
    
    def _get_excel_max_date(self, product_id):
        df = pd.read_excel(
            self.config['path'], 
            sheet_name=self.config.get('sheet', 0), 
            engine="openpyxl"
        )
        df['dt'] = pd.to_datetime(df['dt'], errors='coerce')
        df = df.dropna(subset=['dt'])
        product_data = df[df['product_id'] == product_id]
        if product_data.empty:
            return None
        return product_data['dt'].max().to_pydatetime()
    
    def _get_mongodb_max_date(self, product_id):
        client = pymongo.MongoClient(self.config['connection_string'])
        db = client[self.config['database']]
        collection = db[self.config['collection']]
        
        pipeline = [
            {'$match': {'product_id': product_id}},
            {'$group': {'_id': None, 'max_date': {'$max': '$dt'}}}
        ]
        
        result = list(collection.aggregate(pipeline))
        client.close()
        
        if result and result[0]['max_date']:
            return datetime.strptime(result[0]['max_date'], '%Y-%m-%d')
        return None
        
    def get_product_data(self, product_id: int, days: int = 30):
        # Get the maximum date for this specific product
        end_date = self.get_max_date_for_product(product_id)
        
        if end_date is None:
            raise ValueError(f"No data found for product_id: {product_id}")
        
        start_date = end_date - timedelta(days=days)
        
        if self.db_type == 'sqlite':
            return self._get_sqlite_data(product_id, start_date, end_date)
        elif self.db_type == 'mysql':
            return self._get_mysql_data(product_id, start_date, end_date)
        elif self.db_type == 'postgresql':
            return self._get_postgresql_data(product_id, start_date, end_date)
        elif self.db_type == 'csv':
            return self._get_csv_data(product_id, start_date, end_date)
        elif self.db_type == 'excel':
            return self._get_excel_data(product_id, start_date, end_date)
        elif self.db_type == 'mongodb':
            return self._get_mongodb_data(product_id, start_date, end_date)
        else:
            raise ValueError(f"Unsupported database type: {self.db_type}")
    
    def _get_sqlite_data(self, product_id, start_date, end_date):
        conn = sqlite3.connect(self.config['path'])
        query = """
        SELECT * FROM sales_data 
        WHERE product_id = ? AND dt >= ? AND dt <= ?
        ORDER BY dt
        """
        df = pd.read_sql_query(query, conn, params=[product_id, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')])
        conn.close()
        return df
    
    def _get_mysql_data(self, product_id, start_date, end_date):
        engine = create_engine(f"mysql+pymysql://{self.config['user']}:{self.config['password']}@{self.config['host']}:{self.config['port']}/{self.config['database']}")
        query = """
        SELECT * FROM sales_data 
        WHERE product_id = %s AND dt >= %s AND dt <= %s
        ORDER BY dt
        """
        df = pd.read_sql_query(query, engine, params=[product_id, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')])
        return df
    
    def _get_postgresql_data(self, product_id, start_date, end_date):
        engine = create_engine(f"postgresql://{self.config['user']}:{self.config['password']}@{self.config['host']}:{self.config['port']}/{self.config['database']}")
        query = """
        SELECT * FROM sales_data 
        WHERE product_id = %s AND dt >= %s AND dt <= %s
        ORDER BY dt
        """
        df = pd.read_sql_query(query, engine, params=[product_id, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d')])
        return df
    
    def _get_csv_data(self, product_id, start_date, end_date):
        df = pd.read_csv(self.config['path'])
        df['dt'] = pd.to_datetime(df['dt'])
        mask = (df['product_id'] == product_id) & (df['dt'] >= start_date) & (df['dt'] <= end_date)
        return df[mask].sort_values('dt')
    
    def _get_excel_data(self, product_id, start_date, end_date):
        # Read Excel file & sheet (default = first sheet if not set)
        df = pd.read_excel(
            self.config['path'], 
            sheet_name=self.config.get('sheet', 0), 
            engine="openpyxl"   # Explicit engine (avoids warnings/errors)
        )

        # Ensure 'dt' column is datetime
        df['dt'] = pd.to_datetime(df['dt'], errors='coerce')

        # Drop rows where dt failed to parse
        df = df.dropna(subset=['dt'])

        # Filter based on product_id and date range
        mask = (
            (df['product_id'] == product_id) & 
            (df['dt'] >= pd.to_datetime(start_date)) & 
            (df['dt'] <= pd.to_datetime(end_date))
        )

        return df.loc[mask].sort_values('dt').reset_index(drop=True)

    
    def _get_mongodb_data(self, product_id, start_date, end_date):
        client = pymongo.MongoClient(self.config['connection_string'])
        db = client[self.config['database']]
        collection = db[self.config['collection']]
        
        query = {
            'product_id': product_id,
            'dt': {'$gte': start_date.strftime('%Y-%m-%d'), '$lte': end_date.strftime('%Y-%m-%d')}
        }
        
        cursor = collection.find(query).sort('dt', 1)
        data = list(cursor)
        client.close()
        return pd.DataFrame(data)

def preprocess_for_model(df):
    df_processed = df.copy()
    
    df_processed['dt'] = pd.to_datetime(df_processed['dt'])
    
    df_processed["target_for_forecast"] = df_processed["sale_amount"].where(
        df_processed["stock_hour6_22_cnt"] == 0, np.nan
    )
    
    # Use pandas newer method for fillna
    df_processed["target_for_forecast"] = (
        df_processed.groupby(["store_id", "product_id"])["target_for_forecast"]
        .transform(lambda s: s.fillna(method="ffill").fillna(method="bfill") if hasattr(s, 'fillna') else s.ffill().bfill())
    )
    
    product_medians = df_processed.groupby("product_id")["sale_amount"].median()
    df_processed["target_for_forecast"] = df_processed.apply(
        lambda row: product_medians[row["product_id"]] if pd.isna(row["target_for_forecast"]) else row["target_for_forecast"],
        axis=1
    )
    
    df_processed["target_for_forecast"].fillna(df_processed["sale_amount"].median(), inplace=True)
    
    df_processed["dayofweek"] = df_processed["dt"].dt.dayofweek
    df_processed["weekofyear"] = df_processed["dt"].dt.isocalendar().week.astype(int)
    df_processed["month"] = df_processed["dt"].dt.month
    df_processed["is_weekend"] = (df_processed["dayofweek"] >= 5).astype(int)
    
    df_processed = df_processed.sort_values(["store_id", "product_id", "dt"])
    
    for lag in [1, 7, 30]:
        df_processed[f"lag_{lag}"] = (
            df_processed.groupby(["store_id", "product_id"])["target_for_forecast"].shift(lag)
        )
    
    df_processed["rolling_7"] = (
        df_processed.groupby(["store_id", "product_id"])["target_for_forecast"]
        .shift(1).rolling(7, min_periods=1).mean()
    )
    df_processed["rolling_30"] = (
        df_processed.groupby(["store_id", "product_id"])["target_for_forecast"]
        .shift(1).rolling(30, min_periods=1).mean()
    )
    
    df_processed["discount"] = 1 - df_processed["discount"]
    
    columns_to_drop = ['hours_sale', 'hours_stock_status', 'dt', 'sale_amount']
    columns_to_drop = [col for col in columns_to_drop if col in df_processed.columns]
    df_processed = df_processed.drop(columns=columns_to_drop)
    
    for col in df_processed.columns:
        if df_processed[col].dtype in ['float64', 'int64'] and df_processed[col].isna().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    return df_processed

class ModelManager:
    def __init__(self, scaler_path="scaler.pkl", model_path="best_model.pkl"):
        self.scaler = None
        self.model = None
        self.scaler_path = scaler_path
        self.model_path = model_path
        self.load_error = None
        
        # Try to load models, but don't fail if they're not available
        try:
            self.scaler = self._load_scaler(scaler_path)
            self.model = self._load_model(model_path)
            print("Models loaded successfully")
        except Exception as e:
            self.load_error = str(e)
            print(f"Warning: Could not load models - {str(e)}")
            self.scaler = None
            self.model = None
    
    def _load_scaler(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Scaler file not found: {path}")
        
        if not SKLEARN_AVAILABLE:
            raise ModuleNotFoundError("scikit-learn is required to load the scaler")
        
        # Suppress version warnings when loading
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(path)
    
    def _load_model(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        try:
            # Try different loading methods based on file extension
            if path.endswith('.pkl'):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return joblib.load(path)
            
            elif path.endswith('.txt'):
                # Handle LightGBM text model
                try:
                    return lgb.Booster(model_file=path)
                except Exception as e:
                    raise ValueError(f"Could not load LightGBM model from {path}: {str(e)}")
            
            else:
                # Default to joblib for unknown extensions
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return joblib.load(path)
        
        except Exception as e:
            raise ValueError(f"Failed to load model from {path}: {str(e)}")

    def predict_with_percentage_change(self, processed_data):
        """
        Predict and return percentage change compared to last target_for_forecast value
        Uses fallback methods if the last value is NaN or zero
        """
        if self.scaler is None or self.model is None:
            error_msg = "Models are not loaded."
            if self.load_error:
                error_msg += f" Load error: {self.load_error}"
            raise ValueError(error_msg)
        
        if processed_data.empty:
            raise ValueError("No data available for prediction")
        
        # Get the baseline value (old value) using fallback strategy
        baseline_value = self._get_baseline_value(processed_data)
        
        if baseline_value is None or baseline_value == 0:
            raise ValueError("Cannot calculate percentage change: no valid baseline value found")
        
        latest_row = processed_data.iloc[-1:].copy()
        
        feature_columns = [col for col in latest_row.columns if col not in ['target_for_forecast']]
        X = latest_row[feature_columns]
        
        try:
            X_scaled = self.scaler.transform(X)
            predicted_value = self.model.predict(X_scaled)[0]  # New value
            
            # Calculate percentage change: ((new - old) / old) * 100
            percentage_change = ((predicted_value - baseline_value) / baseline_value) * 100
            
            # Round to 1 decimal place
            return round(percentage_change, 1)
            
        except Exception as e:
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def _get_baseline_value(self, processed_data):
        """
        Get baseline value for percentage change calculation with fallback strategy:
        1. Last non-NaN, non-zero target_for_forecast value
        2. Mean of last 7 non-NaN, non-zero values
        3. Mean of last 30 non-NaN, non-zero values  
        4. Overall mean of non-NaN, non-zero values
        5. Median of non-NaN, non-zero values
        """
        target_values = processed_data['target_for_forecast']
        
        # Strategy 1: Last non-NaN, non-zero value
        for i in range(len(target_values) - 1, -1, -1):
            val = target_values.iloc[i]
            if pd.notna(val) and val != 0:
                return float(val)
        
        # Filter out NaN and zero values for remaining strategies
        valid_values = target_values[(pd.notna(target_values)) & (target_values != 0)]
        
        if valid_values.empty:
            return None
        
        # Strategy 2: Mean of last 7 valid values
        if len(valid_values) >= 7:
            return float(valid_values.tail(7).mean())
        
        # Strategy 3: Mean of last 30 valid values (or all if less than 30)
        if len(valid_values) >= 3:
            last_values = valid_values.tail(min(30, len(valid_values)))
            return float(last_values.mean())
        
        # Strategy 4: Overall mean of valid values
        if len(valid_values) >= 1:
            return float(valid_values.mean())
        
        # Strategy 5: Median as final fallback
        return float(valid_values.median()) if not valid_values.empty else None
    
    def predict(self, processed_data):
        # Keep the original predict method for backward compatibility if needed
        if self.scaler is None or self.model is None:
            error_msg = "Models are not loaded."
            if self.load_error:
                error_msg += f" Load error: {self.load_error}"
            raise ValueError(error_msg)
        
        if processed_data.empty:
            raise ValueError("No data available for prediction")
        
        latest_row = processed_data.iloc[-1:].copy()
        
        feature_columns = [col for col in latest_row.columns if col not in ['target_for_forecast']]
        X = latest_row[feature_columns]
        
        try:
            X_scaled = self.scaler.transform(X)
            prediction = self.model.predict(X_scaled)
            return float(prediction[0])
        except Exception as e:
            raise ValueError(f"Prediction failed: {str(e)}")
    
    def is_ready(self):
        """Check if models are loaded and ready for prediction"""
        return self.scaler is not None and self.model is not None
    
    def get_status(self):
        """Get detailed status information"""
        return {
            "scaler_loaded": self.scaler is not None,
            "model_loaded": self.model is not None,
            "load_error": self.load_error,
            "scaler_file_exists": os.path.exists(self.scaler_path),
            "model_file_exists": os.path.exists(self.model_path)
        }

# Configuration
DB_CONFIG = {
    'type': 'excel',
    'path': 'eval_data_30000.xlsx'
}

# Initialize managers
db_manager = DatabaseManager(DB_CONFIG)
model_manager = ModelManager()

# Helper function for single product prediction
def predict_single_product(product_id: int):
    """Helper function to predict sales percentage change for a single product"""
    # Get data from database
    raw_data = db_manager.get_product_data(product_id, days=30)
    
    if raw_data.empty:
        raise ValueError(f"No data found for product_id: {product_id}")
    
    # Preprocess data
    processed_data = preprocess_for_model(raw_data)
    
    # Make prediction and get percentage change
    percentage_change = model_manager.predict_with_percentage_change(processed_data)
    
    return PredictionResponse(
        product_id=product_id,
        predicted_change_percentage=percentage_change,
        prediction_date=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    )

# ENDPOINT 1: Single Product Prediction
@app.post("/predict", response_model=PredictionResponse)
async def predict_sales(request: PredictionRequest):
    try:
        # Check if models are ready
        if not model_manager.is_ready():
            status = model_manager.get_status()
            missing_files = []
            if not status["scaler_file_exists"]:
                missing_files.append("scaler.pkl")
            if not status["model_file_exists"]:
                missing_files.append("best_model.pkl")
            
            error_msg = ""
            if missing_files:
                error_msg += f"Model files missing: {', '.join(missing_files)}. "
            if not SKLEARN_AVAILABLE:
                error_msg += "scikit-learn is not installed. "
            if status["load_error"]:
                error_msg += f"Load error: {status['load_error']}"
            
            raise HTTPException(status_code=503, detail=error_msg.strip())
        
        return predict_single_product(request.product_id)
        
    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=f"Model files not found: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# ENDPOINT 2: Batch Product Predictions
@app.post("/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch_sales(request: BatchPredictionRequest):
    try:
        # Check if models are ready
        if not model_manager.is_ready():
            status = model_manager.get_status()
            missing_files = []
            if not status["scaler_file_exists"]:
                missing_files.append("scaler.pkl")
            if not status["model_file_exists"]:
                missing_files.append("best_model.pkl")
            
            error_msg = ""
            if missing_files:
                error_msg += f"Model files missing: {', '.join(missing_files)}. "
            if not SKLEARN_AVAILABLE:
                error_msg += "scikit-learn is not installed. "
            if status["load_error"]:
                error_msg += f"Load error: {status['load_error']}"
            
            raise HTTPException(status_code=503, detail=error_msg.strip())
        
        # Validate input
        if not request.product_ids:
            raise HTTPException(status_code=400, detail="product_ids list cannot be empty")
        
        if len(request.product_ids) > 100:  # Limit batch size
            raise HTTPException(status_code=400, detail="Maximum 100 product_ids allowed per batch")
        
        predictions = []
        errors = []
        successful_count = 0
        failed_count = 0
        
        for product_id in request.product_ids:
            try:
                prediction = predict_single_product(product_id)
                predictions.append(prediction)
                successful_count += 1
            except Exception as e:
                error_info = {
                    "product_id": product_id,
                    "error": str(e)
                }
                errors.append(error_info)
                failed_count += 1
        
        return BatchPredictionResponse(
            predictions=predictions,
            successful_predictions=successful_count,
            failed_predictions=failed_count,
            errors=errors if errors else None
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {str(e)}")

@app.get("/health")
async def health_check():
    model_status = "ready" if model_manager.is_ready() else "not ready"
    sklearn_status = "available" if SKLEARN_AVAILABLE else "not available"
    
    status_details = model_manager.get_status()
    
    return {
        "status": "healthy", 
        "timestamp": datetime.now().isoformat(),
        "model_status": model_status,
        "sklearn_status": sklearn_status,
        "model_details": status_details
    }

@app.get("/status")
async def status_check():
    """Detailed status endpoint"""
    status_details = model_manager.get_status()
    
    return {
        "api_version": "1.0.0",
        "sklearn_available": SKLEARN_AVAILABLE,
        "model_ready": model_manager.is_ready(),
        "database_config": DB_CONFIG['type'],
        **status_details
    }

@app.get("/")
async def root():
    return {
        "message": "Sales Forecasting API", 
        "version": "1.0.0",
        "endpoints": {
            "/predict": "Single product prediction (percentage change)",
            "/predict-batch": "Batch products prediction (percentage change)",
            "/health": "Health check",
            "/status": "Detailed status",
            "/product/{product_id}/max_date": "Get max date for product",
            "/debug/model": "Debug model loading"
        }
    }

# Add a debug endpoint to help diagnose model loading issues
@app.get("/debug/model")
async def debug_model():
    """Debug endpoint to check model file contents"""
    try:
        scaler_exists = os.path.exists("scaler.pkl")
        model_exists = os.path.exists("best_model.pkl")
        
        debug_info = {
            "scaler_file_exists": scaler_exists,
            "model_file_exists": model_exists,
            "sklearn_available": SKLEARN_AVAILABLE
        }
        
        if model_exists:
            try:
                with open("best_model.pkl", 'r', encoding='utf-8') as f:
                    content = f.read()
                    debug_info["model_file_preview"] = content[:200]
                    debug_info["model_file_size"] = len(content)
            except Exception as e:
                debug_info["model_file_read_error"] = str(e)
        
        if scaler_exists:
            debug_info["scaler_file_size"] = os.path.getsize("scaler.pkl")
        
        return debug_info
        
    except Exception as e:
        return {"error": str(e)}

# Add endpoint to check max date for a product
@app.get("/product/{product_id}/max_date")
async def get_product_max_date(product_id: int):
    """Get the maximum date available for a specific product"""
    try:
        max_date = db_manager.get_max_date_for_product(product_id)
        if max_date is None:
            raise HTTPException(status_code=404, detail=f"No data found for product_id: {product_id}")
        
        return {
            "product_id": product_id,
            "max_date": max_date.strftime('%Y-%m-%d'),
            "max_datetime": max_date.isoformat()
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving max date: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)