from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import keras

from src.data_fetcher import get_data
from src.seasonal_analysis import predict_seasonal_change
from src.utils import prepare_sequence_for_lstm

logger = logging.getLogger(__name__)

app = FastAPI(
    title="AQI Forecast API",
    description="Predict next-day AQI using an LSTM model.",
    version="2.0.0",
)

MODEL_PATH = Path("models/model.keras")
SCALER_PATH = Path("models/scaler.joblib")
SEQUENCE_LENGTH = 14

model: Optional[Any] = None
scaler: Optional[Any] = None
sequence_length: int = SEQUENCE_LENGTH
model_name = "LSTM"


class PredictionRequest(BaseModel):
    city: str = Field("Delhi", description="City supported by OpenAQ.")
    days_of_history: int = Field(
        90,
        ge=SEQUENCE_LENGTH + 1,
        le=730,
        description="Number of days to fetch from OpenAQ.",
    )
    parameter: str = Field("pm25", description="OpenAQ parameter, e.g., pm25 or pm10")


class SeasonalInfo(BaseModel):
    current_season: str
    seasonal_pattern: Optional[float] = None
    seasonal_change: Optional[float] = None
    next_season: str
    forecast_trend: Optional[float] = None


class PredictionResponse(BaseModel):
    predicted_aqi: float
    city: str
    model: str
    seasonal_info: Optional[SeasonalInfo] = None


def _load_artifacts() -> None:
    global model, scaler, sequence_length
    if MODEL_PATH.exists():
        try:
            model = keras.models.load_model(str(MODEL_PATH))
            logger.info("Loaded LSTM model from %s", MODEL_PATH)
        except Exception as e:
            logger.error("Failed to load LSTM model: %s", e)
            model = None
    else:
        logger.warning("LSTM model artifact missing at %s", MODEL_PATH)

    if SCALER_PATH.exists():
        try:
            scaler_obj = joblib.load(SCALER_PATH)
            if isinstance(scaler_obj, dict):
                scaler = scaler_obj.get("scaler")
                sequence_length = scaler_obj.get("sequence_length", SEQUENCE_LENGTH)
            else:
                scaler = scaler_obj
                sequence_length = SEQUENCE_LENGTH
            logger.info("Loaded scaler with sequence_length=%d", sequence_length)
        except Exception as e:
            logger.error("Failed to load scaler: %s", e)
            scaler = None
    else:
        logger.warning("Scaler artifact missing at %s", SCALER_PATH)

    app.state.model_ready = bool(model and scaler)


@app.on_event("startup")
async def startup_event() -> None:
    _load_artifacts()


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "service": "AQI Forecast API",
        "model": model_name,
        "model_loaded": bool(model),
        "docs": "/docs",
    }


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": bool(model),
        "scaler_loaded": bool(scaler),
        "sequence_length": sequence_length,
        "model_type": model_name,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    if not model or not scaler:
        raise HTTPException(status_code=503, detail="Model is not available. Run training first.")

    history = get_data(city=request.city, days=request.days_of_history, parameter=request.parameter)
    if len(history) < sequence_length:
        raise HTTPException(
            status_code=400,
            detail=f"Not enough history for LSTM. Need at least {sequence_length} days.",
        )

    # Prepare sequence for LSTM
    sequence = prepare_sequence_for_lstm(history, sequence_length=sequence_length, scaler=scaler)

    # Make prediction
    prediction_scaled = model.predict(sequence, verbose=0)
    
    # Inverse transform to get actual AQI value
    prediction = float(scaler.inverse_transform(prediction_scaled)[0, 0])

    # Calculate seasonal analysis
    last_date = history["date"].iloc[-1]
    prediction_date = last_date + timedelta(days=1)
    seasonal_data = predict_seasonal_change(history, prediction, prediction_date)

    seasonal_info = None
    if seasonal_data.get("current_season"):
        seasonal_info = SeasonalInfo(
            current_season=seasonal_data["current_season"],
            seasonal_pattern=seasonal_data.get("seasonal_pattern"),
            seasonal_change=seasonal_data.get("seasonal_change"),
            next_season=seasonal_data.get("next_season", "Unknown"),
            forecast_trend=seasonal_data.get("forecast_trend"),
        )

    return PredictionResponse(
        predicted_aqi=prediction,
        city=request.city,
        model=model_name,
        seasonal_info=seasonal_info,
    )
