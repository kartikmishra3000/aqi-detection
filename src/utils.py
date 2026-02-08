from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd


def prepare_input_for_prediction(history_df: pd.DataFrame, n_lags: int = 14) -> pd.DataFrame:
    """
    Build a feature row that matches the training schema for next-day prediction.
    For RandomForest (legacy support).
    """
    if history_df.empty:
        raise ValueError("History dataframe is empty.")
    df = history_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) < n_lags:
        raise ValueError(f"At least {n_lags} records are required to build features.")

    last_known_date = df["date"].iloc[-1]
    prediction_date = last_known_date + timedelta(days=1)

    feature_dict: dict[str, float] = {}
    for lag in range(1, n_lags + 1):
        feature_dict[f"lag_{lag}"] = float(df["aqi"].iloc[-lag])

    recent_window = df["aqi"].tail(7)
    feature_dict["rolling_mean_7"] = float(recent_window.mean())
    feature_dict["rolling_std_7"] = float(recent_window.std(ddof=0))

    feature_dict["day_of_week"] = float(prediction_date.dayofweek)
    feature_dict["month"] = float(prediction_date.month)

    return pd.DataFrame([feature_dict])


def prepare_sequence_for_lstm(history_df: pd.DataFrame, sequence_length: int = 14, scaler=None) -> np.ndarray:
    """
    Prepare input sequence for LSTM prediction.
    Returns scaled sequence ready for LSTM model.
    """
    if history_df.empty:
        raise ValueError("History dataframe is empty.")
    
    df = history_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if len(df) < sequence_length:
        raise ValueError(f"At least {sequence_length} records are required for LSTM prediction.")

    # Extract last sequence_length AQI values
    aqi_values = df["aqi"].tail(sequence_length).values.reshape(-1, 1)
    
    # Scale using the provided scaler
    if scaler is None:
        raise ValueError("Scaler is required for LSTM prediction.")
    
    aqi_scaled = scaler.transform(aqi_values)
    
    # Reshape for LSTM: (1, sequence_length, n_features)
    sequence = aqi_scaled.reshape((1, sequence_length, 1))
    
    return sequence
