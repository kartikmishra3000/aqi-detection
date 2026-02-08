from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def get_season(month: int) -> str:
    """Map month to season (Northern Hemisphere)."""
    if month in [12, 1, 2]:
        return "Winter"
    elif month in [3, 4, 5]:
        return "Spring"
    elif month in [6, 7, 8]:
        return "Summer"
    else:
        return "Autumn"


def analyze_seasonal_patterns(
    df: pd.DataFrame,
    min_days: int = 90,
) -> Dict[str, float]:
    """
    Analyze historical AQI data to extract seasonal patterns.
    Returns average AQI per season.
    """
    if df.empty or "date" not in df.columns or "aqi" not in df.columns:
        return {}

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    if len(data) < min_days:
        return {}

    data["month"] = data["date"].dt.month
    data["season"] = data["month"].apply(get_season)

    seasonal_stats = data.groupby("season")["aqi"].agg(["mean", "std", "count"]).to_dict("index")

    result: Dict[str, float] = {}
    for season in ["Winter", "Spring", "Summer", "Autumn"]:
        if season in seasonal_stats:
            result[f"{season.lower()}_mean"] = float(seasonal_stats[season]["mean"])
            result[f"{season.lower()}_std"] = float(seasonal_stats[season].get("std", 0.0))
            result[f"{season.lower()}_count"] = float(seasonal_stats[season]["count"])

    return result


def predict_seasonal_change(
    history_df: pd.DataFrame,
    predicted_aqi: float,
    prediction_date: Optional[datetime] = None,
) -> Dict[str, any]:
    """
    Predict seasonal changes based on historical patterns and the predicted AQI.
    
    Returns:
        - current_season: Season of the prediction date
        - seasonal_pattern: Historical average for that season
        - seasonal_change: Expected change (predicted vs historical average)
        - next_season: Upcoming season
        - forecast_trend: Expected trend for next season
    """
    if history_df.empty or "date" not in history_df.columns:
        return {
            "current_season": "Unknown",
            "seasonal_pattern": None,
            "seasonal_change": None,
            "next_season": "Unknown",
            "forecast_trend": None,
            "seasonal_analysis": {},
        }

    data = history_df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    if prediction_date is None:
        last_date = data["date"].iloc[-1]
        prediction_date = last_date + timedelta(days=1)

    current_month = prediction_date.month
    current_season = get_season(current_month)

    seasonal_patterns = analyze_seasonal_patterns(data)

    current_season_key = f"{current_season.lower()}_mean"
    seasonal_avg = seasonal_patterns.get(current_season_key)

    seasonal_change = None
    if seasonal_avg is not None:
        seasonal_change = predicted_aqi - seasonal_avg

    next_season = get_season((current_month % 12) + 1)
    if next_season == current_season:
        next_season = get_season((current_month + 3) % 12 + 1)

    next_season_key = f"{next_season.lower()}_mean"
    next_season_avg = seasonal_patterns.get(next_season_key)

    forecast_trend = None
    if next_season_avg is not None and seasonal_avg is not None:
        forecast_trend = next_season_avg - seasonal_avg

    return {
        "current_season": current_season,
        "seasonal_pattern": float(seasonal_avg) if seasonal_avg is not None else None,
        "seasonal_change": float(seasonal_change) if seasonal_change is not None else None,
        "next_season": next_season,
        "forecast_trend": float(forecast_trend) if forecast_trend is not None else None,
        "seasonal_analysis": seasonal_patterns,
    }


def forecast_seasonal_trends(
    history_df: pd.DataFrame,
    forecast_days: int = 90,
) -> pd.DataFrame:
    """
    Forecast seasonal trends for the next N days based on historical patterns.
    Returns a DataFrame with date, predicted_aqi (based on seasonal average), and season.
    """
    if history_df.empty or "date" not in history_df.columns:
        return pd.DataFrame()

    data = history_df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date").reset_index(drop=True)

    last_date = data["date"].iloc[-1]
    future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=forecast_days, freq="D")

    seasonal_patterns = analyze_seasonal_patterns(data)

    forecast_data = []
    for date in future_dates:
        season = get_season(date.month)
        season_key = f"{season.lower()}_mean"
        seasonal_avg = seasonal_patterns.get(season_key, np.nan)

        forecast_data.append(
            {
                "date": date,
                "predicted_aqi": seasonal_avg,
                "season": season,
            }
        )

    return pd.DataFrame(forecast_data)


def get_seasonal_summary(history_df: pd.DataFrame) -> Dict[str, any]:
    """
    Get a summary of seasonal patterns for visualization.
    """
    if history_df.empty:
        return {}

    patterns = analyze_seasonal_patterns(history_df)
    if not patterns:
        return {}

    seasons = ["winter", "spring", "summer", "autumn"]
    summary = {
        "seasons": [],
        "averages": [],
        "std_devs": [],
    }

    for season in seasons:
        mean_key = f"{season}_mean"
        std_key = f"{season}_std"
        if mean_key in patterns:
            summary["seasons"].append(season.capitalize())
            summary["averages"].append(patterns[mean_key])
            summary["std_devs"].append(patterns.get(std_key, 0.0))

    return summary

