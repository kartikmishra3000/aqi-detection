from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import requests

DATA_DIR = Path("data")
SAMPLE_DATA_PATH = DATA_DIR / "sample_aqi.csv"
CITY_DAY_CSV = Path("city_day.csv")  # Primary data source
OPENAQ_URL = "https://api.openaq.org/v2/measurements"

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _fetch_from_openaq(
    city: str,
    parameter: str = "pm25",
    days: int = 180,
    per_page: int = 100,
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch daily AQI-like values from OpenAQ."""
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days)
    params = {
        "city": city,
        "parameter": parameter,
        "date_from": start_date.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_to": end_date.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": per_page,
        "page": 1,
        "sort": "desc",
        "order_by": "datetime",
    }

    measurements: list[dict[str, float | str]] = []
    try:
        while True:
            response = requests.get(OPENAQ_URL, params=params, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            results = payload.get("results", [])
            if not results:
                break

            for item in results:
                value = item.get("value")
                if value is None:
                    continue
                date_utc = item.get("date", {}).get("utc")
                if not date_utc:
                    continue
                measurements.append(
                    {
                        "date": date_utc.split("T")[0],
                        "aqi": float(value),
                        "city": city,
                        "source": "openaq",
                    }
                )

            meta = payload.get("meta", {})
            found = meta.get("found", 0)
            limit = meta.get("limit", per_page)
            if params["page"] * limit >= found:
                break
            params["page"] += 1
    except requests.RequestException as exc:
        logger.warning("OpenAQ request failed: %s", exc)
        return pd.DataFrame()

    if not measurements:
        return pd.DataFrame()

    df = pd.DataFrame(measurements)
    df["date"] = pd.to_datetime(df["date"])
    daily = (
        df.groupby(df["date"].dt.date)["aqi"]
        .mean()
        .reset_index()
        .rename(columns={"date": "date", "aqi": "aqi"})
    )
    daily["city"] = city
    daily["source"] = "openaq"
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def _generate_synthetic_data(
    city: str,
    days: int = 180,
    seed: Optional[int] = 42,
) -> pd.DataFrame:
    """Generate a realistic synthetic AQI time series."""
    rng = np.random.default_rng(seed)
    end_date = datetime.utcnow().date()
    idx = pd.date_range(end=end_date, periods=days, freq="D")

    seasonal = 20 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
    weekly = 10 * np.cos(2 * np.pi * idx.dayofweek / 7)
    trend = np.linspace(-5, 5, days)
    noise = rng.normal(0, 8, days)

    base_level: float = 110.0
    aqi_values = np.clip(base_level + seasonal + weekly + trend + noise, 20, 400)

    df = pd.DataFrame(
        {
            "date": idx,
            "aqi": aqi_values,
            "city": city,
            "source": "synthetic",
        }
    )
    return df


def _load_from_city_day_csv(
    city: str = "Delhi",
    days: Optional[int] = None,
) -> pd.DataFrame:
    """Load data from city_day.csv file."""
    if not CITY_DAY_CSV.exists():
        logger.warning("city_day.csv not found at %s", CITY_DAY_CSV)
        return pd.DataFrame()

    try:
        df = pd.read_csv(CITY_DAY_CSV)
        # Standardize column names
        columns = {col.lower().strip(): col for col in df.columns}
        date_col = columns.get("date")
        city_col = columns.get("city")
        aqi_col = columns.get("aqi")

        if not all([date_col, city_col, aqi_col]):
            logger.warning("Required columns not found in city_day.csv")
            return pd.DataFrame()

        # Filter by city
        df_filtered = df[df[city_col].str.strip().str.lower() == city.lower()].copy()
        if df_filtered.empty:
            logger.warning("City '%s' not found in city_day.csv", city)
            return pd.DataFrame()

        # Prepare dataframe
        result = df_filtered[[date_col, aqi_col, city_col]].copy()
        result.columns = ["date", "aqi", "city"]
        result["date"] = pd.to_datetime(result["date"], errors="coerce")
        result["aqi"] = pd.to_numeric(result["aqi"], errors="coerce")

        # Remove rows with missing AQI
        result = result.dropna(subset=["date", "aqi"])
        result = result.sort_values("date").reset_index(drop=True)

        # Limit to last N days if specified
        if days and len(result) > 0:
            result = result.tail(days)

        result["source"] = "city_day_csv"
        logger.info("Loaded %d records for %s from city_day.csv", len(result), city)
        return result

    except Exception as e:
        logger.error("Error loading city_day.csv: %s", e)
        return pd.DataFrame()


def get_data(
    city: str = "Delhi",
    days: int = 180,
    parameter: Literal["pm25", "pm10", "so2", "no2"] = "pm25",
) -> pd.DataFrame:
    """Public entry point for retrieving AQI data."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Fetching AQI data for %s (last %s days)", city, days)

    # Try city_day.csv first
    df = _load_from_city_day_csv(city=city, days=days)
    
    # Fall back to OpenAQ if city_day.csv doesn't have the city
    if df.empty:
        logger.info("Trying OpenAQ API for %s", city)
        df = _fetch_from_openaq(city=city, parameter=parameter, days=days)
    
    # Fall back to synthetic data if all else fails
    if df.empty:
        logger.info("Falling back to synthetic AQI data for %s", city)
        df = _generate_synthetic_data(city=city, days=days)

    df = df.sort_values("date").reset_index(drop=True)
    df.to_csv(SAMPLE_DATA_PATH, index=False)
    logger.info("Saved sample data to %s", SAMPLE_DATA_PATH)
    return df


