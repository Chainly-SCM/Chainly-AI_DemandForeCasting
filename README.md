<div>
  <img src="./assets/DevIgnite.png" width="150" align="left" />
  <img src="./assets/Victories4.png" width="150" align="right" />
</div>
<br>
<h1 align="center">Chainly - Demand Forecasting</h1>


A comprehensive machine learning system for retail demand forecasting using LightGBM and FastAPI. This project provides both model training capabilities and a production-ready API for making sales predictions.

## 🚀 Features

- **Advanced Demand Forecasting**: Uses LightGBM for accurate sales predictions
- **Stockout Handling**: Intelligently handles stockout scenarios to predict true demand
- **Multi-Database Support**: Supports SQLite, MySQL, PostgreSQL, CSV, Excel, and MongoDB
- **RESTful API**: FastAPI-based API with comprehensive endpoints
- **Docker Support**: Containerized deployment with Docker
- **Comprehensive EDA**: Detailed exploratory data analysis with visualizations
- **Feature Engineering**: Advanced time-series features and lag variables

## 🏗️ Project Structure

```
DevIgnite-AI_DemandForeCasting/
├── src/
│   ├── app.py              # FastAPI application
│   └── model.py            # Model training script
├── models/
│   ├── best_model.pkl      # Trained LightGBM model
│   └── scaler.pkl          # Feature scaler
├── notebooks/
│   └── EDA_Demand_Forecasting.ipynb  # Exploratory Data Analysis
├── assets/                 # Project assets and images
├── Dockerfile              # Docker configuration
├── requirements.txt        # Python dependencies
├── sample_data.xlsx        # Sample Of Database
└── README.md               # This file
```
## 📊 Exploratory Data Analysis

The Jupyter notebook (`notebooks/EDA_Demand_Forecasting.ipynb`) provides comprehensive analysis including:

- **Data Overview**: Dataset statistics and structure
- **Univariate Analysis**: Distribution of key variables
- **Multivariate Analysis**: Relationships between features
- **Time Series Analysis**: Trends and seasonality
- **Stockout Analysis**: Impact of inventory on sales
- **Feature Importance**: Mutual information analysis

## 🎯 Key Insights

1. **Seasonality**: Clear weekly patterns with weekend effects
2. **Category Hierarchy**: Strong correlation between category levels and sales
3. **Weather Effects**: Temperature and precipitation show correlation with sales
4. **Promotional Impact**: Discounts show positive correlation with sales volume

## 📈 Model Training

The model training process includes:

1. **Data Preprocessing**:
   - Stockout handling using forward/backward fill
   - Feature engineering with time-based features
   - Lag features (1, 7, 30 days)
   - Rolling window features (7, 30 days)

2. **Feature Engineering**:
   - Time-based features: day of week, month, weekend flag
   - Autoregressive features: lag variables
   - Rolling statistics: moving averages

3. **Model Training**:
   - LightGBM with optimized hyperparameters
   - Early stopping to prevent overfitting

## 📊 Model Evaluation

| Dataset      | RMSE  | MAE   | R²      |
|--------------|-------|-------|---------|
| Training     | 0.379 | 0.201 | 94.25%  |
| Validation   | 0.409 | 0.225 | 93.85%  |
| Test         | 0.423 | 0.223 | 94.43%  |

## 🚀 Deployment
The application is fully containerized and ready for production deployment:

### 🐳 Azure Deployment Using Docker

##### 1. Building an Image Of this Project And run it Local
```bash
# Build image
docker build -t demand-forecasting-api .

# Run container
docker run -p 5000:5000 demand-forecasting-api

# Run with volume mounting for data persistence
docker run -p 5000:5000 -v $(pwd)/models:/app/models demand-forecasting-api
```
##### 2. Push the Image into Azure Container Registry
##### 3. Create Container App on Azure for running the Image
##### 4. Select The consumption plan For Cost Optmization

### Cloud Architecture Diagram
![Demo](./assets/Demand%20Forecasting.gif) 


## 🔌 API Endpoints

The FastAPI application provides the following endpoints:

### Core Endpoints

- **`POST /predict`** - Single product prediction
  ```json
  {
    "product_id": 12345
  }
  ```

- **`POST /predict-batch`** - Batch predictions
  ```json
  {
    "product_ids": [12345, 67890, 11111]
  }
  ```

### Utility Endpoints

- **`GET /health`** - Health check
- **`GET /status`** - Detailed system status
- **`GET /product/{product_id}/max_date`** - Get latest data date for a product
- **`GET /debug/model`** - Debug model loading

### Response Format

```json
{
  "product_id": 12345,
  "predicted_change_percentage": 15.3,
  "prediction_date": "2024-01-15 10:30:00"
}
```

## 🔧 Configuration

The system supports multiple database configurations:

```python
DB_CONFIG = {
    'type': 'excel',  # sqlite, mysql, postgresql, csv, excel, mongodb
    'path': 'sample_data.xlsx'
}
```

## 🛠️ Installation

### Prerequisites
- Python 3.10+
- Docker (optional)

### Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/ieee-victoris-4-0/DevIgnite-AI_DemandForeCasting.git
   cd DevIgnite-AI_DemandForeCasting
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   cd src
   python app.py
   ```
<div>
  <img src="./assets/DevIgnite.png" width="150" align="left" />
  <img src="./assets/Victories4.png" width="150" align="right" />
</div>
