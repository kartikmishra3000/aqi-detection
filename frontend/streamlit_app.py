from __future__ import annotations

import os
import sys
from datetime import timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import keras

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.data_fetcher import get_data
from src.seasonal_analysis import (
    forecast_seasonal_trends,
    get_seasonal_summary,
    predict_seasonal_change,
)
from src.utils import prepare_sequence_for_lstm

st.set_page_config(
    page_title="AQI Forecast Dashboard",
    page_icon="🌫️",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.main { background-color: #0e1117; }
.metric-card {
    padding: 1.5rem;
    border-radius: 0.75rem;
    background: linear-gradient(135deg, #1b1f2a, #10121a);
    color: #f5f7fb;
}
.metric-card h1 {
    font-size: 3rem;
    margin: 0;
    color: #6edffd;
}
.warning-card {
    border-left: 4px solid #f8a14b;
    background: #2d1f0c;
    padding: 1rem;
    border-radius: 0.5rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

def resolve_api_url() -> str:
    env_url = os.getenv("API_URL")
    if env_url:
        return env_url

    candidate_files = [
        Path.home() / ".streamlit" / "secrets.toml",
        ROOT / ".streamlit" / "secrets.toml",
        Path.cwd() / ".streamlit" / "secrets.toml",
    ]
    if any(path.exists() for path in candidate_files):
        try:
            return st.secrets.get("API_URL", "http://localhost:8000")
        except FileNotFoundError:
            pass

    return "http://localhost:8000"


API_URL = resolve_api_url()
MODEL_PATH = ROOT / "models" / "model.keras"
SCALER_PATH = ROOT / "models" / "scaler.joblib"
SEQUENCE_LENGTH = 14

# Get available cities from city_day.csv if it exists
def get_available_cities() -> list[str]:
    """Get list of cities from city_day.csv."""
    city_file = ROOT / "city_day.csv"
    if city_file.exists():
        try:
            df = pd.read_csv(city_file, usecols=["City"])
            cities = sorted(df["City"].dropna().unique().tolist())
            return cities if cities else ["Delhi", "Ahmedabad", "Bengaluru", "Chennai", "Mumbai"]
        except Exception:
            pass
    return ["Delhi", "Ahmedabad", "Bengaluru", "Chennai", "Mumbai", "Kolkata", "Hyderabad"]

CITIES = get_available_cities()
PARAMETERS = ["pm25", "pm10", "so2", "no2"]


@st.cache_data(ttl=3600)
def fetch_history(city: str, days: int, parameter: str) -> pd.DataFrame:
    return get_data(city=city, days=days, parameter=parameter).tail(days)


def parse_uploaded_dataset(file) -> pd.DataFrame:
    """Parse uploaded CSV file, supporting multiple formats including semicolon-delimited AirQuality.csv."""
    # Reset file pointer if it's a file-like object
    if hasattr(file, 'seek'):
        file.seek(0)
    
    # Read first line to detect delimiter
    if hasattr(file, 'read'):
        first_line = file.read(1024).decode('utf-8', errors='ignore')
        if hasattr(file, 'seek'):
            file.seek(0)
        # Check if semicolon-delimited (AirQuality.csv format)
        if ';' in first_line and first_line.count(';') > first_line.count(','):
            delimiter = ';'
        else:
            delimiter = ','
    else:
        delimiter = ','
    
    # Try reading with detected delimiter
    try:
        if hasattr(file, 'seek'):
            file.seek(0)
        df = pd.read_csv(file, sep=delimiter, encoding="utf-8", skipinitialspace=True)
        # Check if we got a single column (parsing error) - all columns merged into one
        if len(df.columns) == 1 and ',' in str(df.columns[0]):
            # Force comma delimiter and re-read
            if hasattr(file, 'seek'):
                file.seek(0)
            df = pd.read_csv(file, sep=",", encoding="utf-8", skipinitialspace=True)
    except (UnicodeDecodeError, pd.errors.ParserError):
        if hasattr(file, 'seek'):
            file.seek(0)
        try:
            df = pd.read_csv(file, sep=delimiter, encoding="latin-1")
            # Check if we got a single column (parsing error)
            if len(df.columns) == 1 and ',' in str(df.columns[0]):
                if hasattr(file, 'seek'):
                    file.seek(0)
                df = pd.read_csv(file, sep=",", encoding="latin-1")
        except pd.errors.ParserError:
            # Fall back to comma delimiter
            if hasattr(file, 'seek'):
                file.seek(0)
            try:
                df = pd.read_csv(file, sep=",", encoding="utf-8")
            except:
                if hasattr(file, 'seek'):
                    file.seek(0)
                df = pd.read_csv(file, sep=",", encoding="latin-1")

    # Final check: if CSV was still parsed incorrectly (single column with comma-separated values)
    if len(df.columns) == 1 and ',' in str(df.columns[0]):
        # The entire header row was read as a single column name
        # Split it manually
        first_col_name = str(df.columns[0])
        column_names = [col.strip() for col in first_col_name.split(',')]
        
        # Re-read the file properly
        if hasattr(file, 'seek'):
            file.seek(0)
        # Read all data
        lines = []
        if hasattr(file, 'readlines'):
            file.seek(0)
            for line in file.readlines():
                if isinstance(line, bytes):
                    line = line.decode('utf-8', errors='ignore')
                lines.append(line.strip())
        elif hasattr(file, 'read'):
            file.seek(0)
            content = file.read()
            if isinstance(content, bytes):
                content = content.decode('utf-8', errors='ignore')
            lines = content.split('\n')
        
        # Parse CSV manually
        data_rows = []
        for line in lines[1:]:  # Skip header
            if line.strip():
                values = [v.strip() for v in line.split(',')]
                if len(values) == len(column_names):
                    data_rows.append(values)
        
        # Create DataFrame
        df = pd.DataFrame(data_rows, columns=column_names)
    
    # Build lowercase mapping for column lookup
    columns = {str(col).lower().strip(): col for col in df.columns}

    # Handle AirQuality.csv format (semicolon, multiple pollutants, no direct AQI)
    if "aqi" not in columns and any(
        col in columns for col in ["co(gt)", "no2(gt)", "pt08.s5(o3)", "nox(gt)"]
    ):
        # Calculate AQI from pollutants (simplified composite index)
        # Convert comma decimals to dot decimals for numeric columns
        pollutant_cols = []
        for col_name in ["CO(GT)", "NO2(GT)", "PT08.S5(O3)", "NOx(GT)"]:
            if col_name in df.columns:
                # Convert comma to dot and handle -200 (missing values)
                df[col_name] = df[col_name].astype(str).str.replace(",", ".").str.replace("-200", "NaN")
                df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
                pollutant_cols.append(col_name)

        if pollutant_cols:
            # Calculate composite AQI: normalize each pollutant and average
            # This is a simplified approach - in production, use proper AQI calculation
            aqi_values = []
            for _, row in df.iterrows():
                values = []
                for col in pollutant_cols:
                    val = row[col]
                    if pd.notna(val) and val > 0:
                        # Simple normalization (adjust thresholds based on actual standards)
                        if col == "CO(GT)":
                            normalized = min(val * 10, 300)  # CO in mg/m³
                        elif col == "NO2(GT)":
                            normalized = min(val * 2, 300)  # NO2 in µg/m³
                        elif col == "PT08.S5(O3)":
                            normalized = min(val / 5, 300)  # O3 sensor
                        elif col == "NOx(GT)":
                            normalized = min(val, 300)  # NOx
                        else:
                            normalized = min(val, 300)
                        values.append(normalized)
                if values:
                    aqi_values.append(sum(values) / len(values))
                else:
                    aqi_values.append(None)

            df["aqi"] = aqi_values
        else:
            raise ValueError("Could not extract AQI from pollutant columns.")

    # Standard format with AQI column
    # Try multiple variations of date column names (case-insensitive)
    date_col = None
    for col in df.columns:
        col_str = str(col)
        col_lower = col_str.lower().strip()
        if col_lower in ["date", "datetime", "dt", "timestamp", "time"]:
            date_col = col
            break
    
    # Fallback: try columns dict
    if not date_col:
        date_col = columns.get("date") or columns.get("datetime")
    
    # Try multiple variations of AQI column names
    aqi_col = None
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower == "aqi":
            aqi_col = col
            break
    
    # Try city column
    city_col = None
    for col in df.columns:
        col_lower = col.lower().strip()
        if col_lower == "city":
            city_col = col
            break

    if not date_col:
        # Debug: show what we're looking for vs what we have
        col_names_lower = [str(c).lower().strip() for c in df.columns]
        available_cols = ", ".join([str(c) for c in df.columns.tolist()])
        raise ValueError(
            f"Dataset must include a 'Date' or 'DateTime' column. "
            f"Available columns: {available_cols}. "
            f"Lowercase column names: {col_names_lower}"
        )
    if not aqi_col and "aqi" not in [c.lower() for c in df.columns]:
        available_cols = ", ".join(df.columns.tolist())
        raise ValueError(
            f"Dataset must include 'AQI' column or pollutant columns to calculate AQI. "
            f"Available columns: {available_cols}"
        )

    # Extract date and AQI
    if aqi_col:
        renamed = df[[date_col, aqi_col]].copy()
    else:
        renamed = df[[date_col, "aqi"]].copy()
    renamed.columns = ["date", "aqi"]

    # Handle city column
    if city_col:
        renamed["city"] = df[city_col]
    else:
        renamed["city"] = "Custom"

    # Parse date - handle DD/MM/YYYY format
    renamed["date"] = pd.to_datetime(renamed["date"], format="mixed", dayfirst=True, errors="coerce")
    # If date parsing fails, try alternative formats
    if renamed["date"].isna().all():
        renamed["date"] = pd.to_datetime(renamed["date"], errors="coerce")

    # Handle time column if present (aggregate to daily)
    if "time" in columns or "Time" in df.columns:
        # For hourly data, aggregate to daily mean
        if len(renamed) > len(renamed["date"].dt.date.unique()):
            daily = renamed.groupby(renamed["date"].dt.date).agg({"aqi": "mean", "city": "first"}).reset_index()
            daily["date"] = pd.to_datetime(daily["date"])
            renamed = daily

    renamed = renamed.dropna(subset=["date", "aqi"])
    renamed["aqi"] = pd.to_numeric(renamed["aqi"], errors="coerce")
    renamed = renamed.dropna(subset=["aqi"])
    renamed["source"] = "uploaded"
    return renamed.sort_values("date").reset_index(drop=True)


@st.cache_resource
def load_local_model() -> Tuple[Optional[object], Optional[object], Optional[int]]:
    """Load LSTM model and scaler."""
    if not MODEL_PATH.exists() or not SCALER_PATH.exists():
        return None, None, None
    try:
        model = keras.models.load_model(str(MODEL_PATH))
        scaler_bundle = joblib.load(SCALER_PATH)
        if isinstance(scaler_bundle, dict):
            scaler = scaler_bundle.get("scaler")
            sequence_length = scaler_bundle.get("sequence_length", SEQUENCE_LENGTH)
        else:
            scaler = scaler_bundle
            sequence_length = SEQUENCE_LENGTH
        return model, scaler, sequence_length
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def predict_with_local_model(history_df: pd.DataFrame) -> Optional[float]:
    """Predict using local LSTM model."""
    model, scaler, sequence_length = load_local_model()
    if not model or not scaler:
        st.warning("Local model artifacts not found. Run training first.")
        return None

    if sequence_length is None:
        sequence_length = SEQUENCE_LENGTH

    try:
        sequence = prepare_sequence_for_lstm(history_df, sequence_length=sequence_length, scaler=scaler)
    except ValueError as exc:
        st.warning(str(exc))
        return None

    # Make prediction
    prediction_scaled = model.predict(sequence, verbose=0)
    
    # Inverse transform to get actual AQI value
    prediction = float(scaler.inverse_transform(prediction_scaled)[0, 0])
    return prediction


def call_prediction_api(payload: Dict[str, str | int]) -> Tuple[Optional[float], Optional[Dict]]:
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=20)
        response.raise_for_status()
        result = response.json()
        predicted_aqi = float(result["predicted_aqi"])
        seasonal_info = result.get("seasonal_info")
        return predicted_aqi, seasonal_info
    except requests.RequestException:
        return None, None


def render_dashboard() -> None:
    st.sidebar.title("Controls")
    data_source = st.sidebar.radio("Data source", ["OpenAQ", "Upload CSV"])

    uploaded_df: Optional[pd.DataFrame] = None
    dataset_cities: list[str] = []

    if data_source == "Upload CSV":
        uploader = st.sidebar.file_uploader("Upload CSV (e.g., city_day.csv)", type=["csv"])
        if uploader:
            try:
                uploaded_df = parse_uploaded_dataset(uploader)
                dataset_cities = sorted(uploaded_df["city"].dropna().unique())
            except ValueError as exc:
                st.sidebar.error(f"{exc}")
        else:
            st.sidebar.info("Download the Kaggle dataset and upload the CSV here.")

    city_choices = dataset_cities if data_source == "Upload CSV" and dataset_cities else CITIES
    city = st.sidebar.selectbox("City", city_choices, index=0 if city_choices else None)
    parameter = st.sidebar.selectbox("Parameter", PARAMETERS, index=0)
    days = st.sidebar.slider("Days of history", min_value=60, max_value=365, value=120, step=5)
    st.sidebar.markdown(f"**API URL:** `{API_URL}`")
    predict_button = st.sidebar.button("Predict AQI", type="primary")

    st.title("🌫️ AQI Forecast – Dark Mode")

    if data_source == "Upload CSV" and uploaded_df is not None:
        history_df = uploaded_df[uploaded_df["city"] == city].tail(days)
    else:
        history_df = fetch_history(city=city, days=days, parameter=parameter)

    col1, col2 = st.columns([2, 3])
    with col1:
        st.subheader(f"Recent AQI ({city})")
        st.line_chart(history_df.set_index("date")["aqi"], height=260)
    with col2:
        st.subheader("Latest Observations")
        st.dataframe(history_df.tail(15).sort_values("date", ascending=False), use_container_width=True, height=260)

    prediction_value: Optional[float] = None
    seasonal_info: Optional[Dict] = None
    used_fallback = False

    if predict_button:
        if data_source == "OpenAQ":
            payload = {"city": city, "days_of_history": days, "parameter": parameter}
            prediction_value, seasonal_info = call_prediction_api(payload)
            if prediction_value is None and not history_df.empty:
                used_fallback = True
                prediction_value = float(history_df["aqi"].iloc[-1])
                # Calculate seasonal info locally for fallback
                if not history_df.empty:
                    from datetime import timedelta
                    last_date = history_df["date"].iloc[-1]
                    prediction_date = last_date + timedelta(days=1)
                    seasonal_data = predict_seasonal_change(history_df, prediction_value, prediction_date)
                    seasonal_info = {
                        "current_season": seasonal_data.get("current_season"),
                        "seasonal_pattern": seasonal_data.get("seasonal_pattern"),
                        "seasonal_change": seasonal_data.get("seasonal_change"),
                        "next_season": seasonal_data.get("next_season"),
                        "forecast_trend": seasonal_data.get("forecast_trend"),
                    }
        elif uploaded_df is not None and not history_df.empty:
            prediction_value = predict_with_local_model(history_df)
            if prediction_value is not None:
                # Calculate seasonal info locally
                from datetime import timedelta
                last_date = history_df["date"].iloc[-1]
                prediction_date = last_date + timedelta(days=1)
                seasonal_data = predict_seasonal_change(history_df, prediction_value, prediction_date)
                seasonal_info = {
                    "current_season": seasonal_data.get("current_season"),
                    "seasonal_pattern": seasonal_data.get("seasonal_pattern"),
                    "seasonal_change": seasonal_data.get("seasonal_change"),
                    "next_season": seasonal_data.get("next_season"),
                    "forecast_trend": seasonal_data.get("forecast_trend"),
                }
        else:
            st.warning("Upload a dataset to run local predictions.")

    if prediction_value is not None:
        col_pred, col_season = st.columns([2, 1])
        
        with col_pred:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown("**Next-day AQI forecast**")
            st.markdown(f"<h1>{prediction_value:.0f}</h1>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with col_season:
            if seasonal_info and seasonal_info.get("current_season"):
                st.markdown("**Seasonal Analysis**")
                st.metric("Current Season", seasonal_info["current_season"])
                if seasonal_info.get("seasonal_pattern") is not None:
                    st.metric(
                        "Seasonal Avg",
                        f"{seasonal_info['seasonal_pattern']:.0f}",
                        delta=f"{seasonal_info.get('seasonal_change', 0):.1f} vs avg",
                    )
                if seasonal_info.get("forecast_trend") is not None:
                    trend_label = "Next Season Trend"
                    trend_value = seasonal_info["forecast_trend"]
                    st.metric(
                        trend_label,
                        f"{seasonal_info.get('next_season', 'N/A')}",
                        delta=f"{trend_value:.1f}",
                    )

        # Seasonal patterns visualization
        if not history_df.empty and len(history_df) >= 90:
            st.subheader("📊 Seasonal Patterns Analysis")
            seasonal_summary = get_seasonal_summary(history_df)
            
            if seasonal_summary and seasonal_summary.get("seasons"):
                col_chart, col_table = st.columns([2, 1])
                
                with col_chart:
                    seasons_df = pd.DataFrame({
                        "Season": seasonal_summary["seasons"],
                        "Average AQI": seasonal_summary["averages"],
                        "Std Dev": seasonal_summary["std_devs"],
                    })
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=seasons_df["Season"],
                        y=seasons_df["Average AQI"],
                        error_y=dict(type="data", array=seasons_df["Std Dev"]),
                        marker_color="#6edffd",
                        name="Seasonal Average",
                    ))
                    if prediction_value:
                        fig.add_hline(
                            y=prediction_value,
                            line_dash="dash",
                            line_color="#f8a14b",
                            annotation_text=f"Predicted: {prediction_value:.0f}",
                        )
                    fig.update_layout(
                        title="Historical Seasonal AQI Patterns",
                        xaxis_title="Season",
                        yaxis_title="AQI",
                        template="plotly_dark",
                        height=350,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                with col_table:
                    st.markdown("**Seasonal Statistics**")
                    st.dataframe(
                        seasons_df.style.format({"Average AQI": "{:.1f}", "Std Dev": "{:.1f}"}),
                        use_container_width=True,
                    )

                # Forecast seasonal trends
                if prediction_value:
                    st.subheader("🔮 Seasonal Forecast Trend")
                    forecast_df = forecast_seasonal_trends(history_df, forecast_days=90)
                    if not forecast_df.empty:
                        fig2 = go.Figure()
                        fig2.add_trace(go.Scatter(
                            x=history_df["date"].tail(60),
                            y=history_df["aqi"].tail(60),
                            mode="lines",
                            name="Historical",
                            line=dict(color="#6edffd", width=2),
                        ))
                        fig2.add_trace(go.Scatter(
                            x=forecast_df["date"],
                            y=forecast_df["predicted_aqi"],
                            mode="lines",
                            name="Seasonal Forecast",
                            line=dict(color="#f8a14b", width=2, dash="dash"),
                        ))
                        # Add a marker for "today" instead of vline to avoid Timestamp issues
                        today_date = history_df["date"].iloc[-1]
                        today_aqi = history_df["aqi"].iloc[-1]
                        fig2.add_trace(go.Scatter(
                            x=[today_date],
                            y=[today_aqi],
                            mode="markers+text",
                            name="Today",
                            marker=dict(size=12, color="gray", symbol="diamond"),
                            text=["Today"],
                            textposition="top center",
                            showlegend=False,
                        ))
                        fig2.update_layout(
                            title="Historical vs Seasonal Forecast (90 days)",
                            xaxis_title="Date",
                            yaxis_title="AQI",
                            template="plotly_dark",
                            height=400,
                        )
                        st.plotly_chart(fig2, use_container_width=True)

        if used_fallback:
            st.markdown(
                '<div class="warning-card">API unavailable. Displaying naive persistence forecast.</div>',
                unsafe_allow_html=True,
            )
        elif data_source == "Upload CSV":
            st.markdown(
                '<div class="warning-card">Prediction computed locally using your uploaded dataset.</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("Click **Predict AQI** to query the backend service.")


def main() -> None:
    render_dashboard()


if __name__ == "__main__":
    main()


