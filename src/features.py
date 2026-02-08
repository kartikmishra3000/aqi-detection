from __future__ import annotations

from typing import Tuple

import pandas as pd


def create_features(df: pd.DataFrame, n_lags: int = 14) -> pd.DataFrame:
    """Create lag, rolling, and calendar features with next-day target."""
    if "aqi" not in df.columns:
        raise ValueError("Input DataFrame must contain an 'aqi' column.")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    for lag in range(1, n_lags + 1):
        data[f"lag_{lag}"] = data["aqi"].shift(lag)

    data["rolling_mean_7"] = data["aqi"].rolling(window=7, min_periods=1).mean()
    data["rolling_std_7"] = data["aqi"].rolling(window=7, min_periods=1).std(ddof=0)
    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month

    data["target"] = data["aqi"].shift(-1)
    data = data.dropna().reset_index(drop=True)
    return data


def time_series_train_test_split(
    feature_df: pd.DataFrame,
    test_size: int = 30,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features into chronological train/test sets."""
    if test_size <= 0:
        raise ValueError("test_size must be positive.")
    if len(feature_df) <= test_size:
        raise ValueError("Not enough rows to create the requested split.")

    train = feature_df.iloc[:-test_size].copy()
    test = feature_df.iloc[-test_size:].copy()

    drop_cols = ["target", "date", "city", "source", "aqi"]

    X_train = train.drop(columns=[c for c in drop_cols if c in train.columns])
    X_test = test.drop(columns=[c for c in drop_cols if c in test.columns])
    y_train = train["target"]
    y_test = test["target"]

    return X_train, X_test, y_train, y_test


