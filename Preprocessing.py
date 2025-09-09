# Data Preprocessor for Sales Forecasting Model
import pandas as pd
import numpy as np

def preprocess_for_model(df):
    """
    Preprocess input data to format it for the model

    Args:
        df: Input DataFrame with raw data

    Returns:
        df_processed: Processed DataFrame ready for model input (with dt kept)
    """

    # Make a copy to avoid modifying original data
    df_processed = df.copy()

    # Convert date to datetime
    df_processed['dt'] = pd.to_datetime(df_processed['dt'])

    # Create target variable (use sale_amount when not out of stock)
    df_processed["target_for_forecast"] = df_processed["sale_amount"].where(
        df_processed["stock_hour6_22_cnt"] == 0, np.nan
    )

    # Fill missing target values
    # Step 1: Forward + backward fill within each group
    df_processed["target_for_forecast"] = (
        df_processed.groupby(["store_id", "product_id"])["target_for_forecast"]
        .transform(lambda s: s.fillna(method="ffill").fillna(method="bfill"))
    )

    # Step 2: Fill with product-level median
    product_medians = df_processed.groupby("product_id")["sale_amount"].median()
    df_processed["target_for_forecast"] = df_processed.apply(
        lambda row: product_medians[row["product_id"]] if pd.isna(row["target_for_forecast"]) else row["target_for_forecast"],
        axis=1
    )

    # Step 3: Global fallback
    df_processed["target_for_forecast"].fillna(df_processed["sale_amount"].median(), inplace=True)

    # Create date features
    df_processed["dayofweek"] = df_processed["dt"].dt.dayofweek
    df_processed["weekofyear"] = df_processed["dt"].dt.isocalendar().week.astype(int)
    df_processed["month"] = df_processed["dt"].dt.month
    df_processed["is_weekend"] = (df_processed["dayofweek"] >= 5).astype(int)

    # Sort data for proper lag calculation
    df_processed = df_processed.sort_values(["store_id", "product_id", "dt"])

    # Create lag features
    for lag in [1, 7, 30]:
        df_processed[f"lag_{lag}"] = (
            df_processed.groupby(["store_id", "product_id"])["target_for_forecast"].shift(lag)
        )

    # Create rolling features
    df_processed["rolling_7"] = (
        df_processed.groupby(["store_id", "product_id"])["target_for_forecast"]
        .shift(1).rolling(7, min_periods=1).mean()
    )
    df_processed["rolling_30"] = (
        df_processed.groupby(["store_id", "product_id"])["target_for_forecast"]
        .shift(1).rolling(30, min_periods=1).mean()
    )

    # Transform discount (convert from rate to percentage)
    df_processed["discount"] = 1 - df_processed["discount"]

    # Remove unnecessary columns (but keep dt for splitting)
    columns_to_drop = ['hours_sale', 'hours_stock_status', 'sale_amount']
    columns_to_drop = [col for col in columns_to_drop if col in df_processed.columns]
    df_processed = df_processed.drop(columns=columns_to_drop)

    # Fill any remaining missing values
    for col in df_processed.columns:
        if df_processed[col].dtype in ['float64', 'int64'] and df_processed[col].isna().any():
            df_processed[col].fillna(df_processed[col].median(), inplace=True)

    return df_processed


if __name__ == "__main__":
    # Load your data
    input_data = pd.read_csv("your_input_data.csv")

    # Preprocess for model
    processed_data = preprocess_for_model(input_data)

    # Save processed data
    processed_data.to_csv("processed_for_model.csv", index=False)

    print(f"Data processed successfully")
    print(f"Input shape: {input_data.shape}")
    print(f"Output shape: {processed_data.shape}")