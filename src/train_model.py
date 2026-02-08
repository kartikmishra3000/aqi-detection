from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import keras
from keras import layers

from src.data_fetcher import get_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "model.keras"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
SEQUENCE_LENGTH = 14  # Number of timesteps to look back
N_FEATURES = 1  # Using only AQI as input feature


def create_sequences(data: np.ndarray, seq_length: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i : i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def _plot_loss_curves(history: keras.callbacks.History, output_dir: Path) -> None:
    """Plot and save training/validation loss curves."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot loss
    epochs_range = range(1, len(history.history['loss']) + 1)
    ax1.plot(epochs_range, history.history['loss'], 'b-', label='Training Loss', linewidth=2)
    if 'val_loss' in history.history:
        ax1.plot(epochs_range, history.history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (MSE)', fontsize=12)
    ax1.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Plot MAE
    if 'mae' in history.history:
        ax2.plot(epochs_range, history.history['mae'], 'b-', label='Training MAE', linewidth=2)
        if 'val_mae' in history.history:
            ax2.plot(epochs_range, history.history['val_mae'], 'r-', label='Validation MAE', linewidth=2)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('MAE', fontsize=12)
        ax2.set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    loss_curve_path = output_dir / "loss_curves.png"
    plt.savefig(loss_curve_path, dpi=300, bbox_inches='tight')
    logger.info("Saved loss curves to %s", loss_curve_path)
    
    # Also save as PDF for better quality
    loss_curve_pdf = output_dir / "loss_curves.pdf"
    plt.savefig(loss_curve_pdf, bbox_inches='tight')
    plt.close()

def plot_loss_curve(history: keras.callbacks.History, save_path: Path) -> None:
    """
    Plot training & validation loss curves from Keras History and save to file.
    """
    # Get loss values
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    if not loss:
        logger.warning("No training loss found in history; skipping loss plot.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(loss, label="train_loss")
    if val_loss:
        plt.plot(val_loss, label="val_loss")
    plt.title("LSTM Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Ensure parent directory exists
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    logger.info("Saved loss curve to %s", save_path)

def plot_mae_curve(history: keras.callbacks.History, save_path: Path) -> None:
    """Plot training & validation MAE curves and save to file."""
    mae = history.history.get("mae", [])
    val_mae = history.history.get("val_mae", [])

    if not mae:
        logger.warning("No MAE values found in history; skipping MAE plot.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(mae, label="train_mae")
    if val_mae:
        plt.plot(val_mae, label="val_mae")
    plt.title("LSTM Training and Validation MAE")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    logger.info("Saved MAE curve to %s", save_path)


def plot_combined_curves(history: keras.callbacks.History, save_path: Path) -> None:
    """Plot combined loss and MAE curves in a single figure."""
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    mae = history.history.get("mae", [])
    val_mae = history.history.get("val_mae", [])

    if not loss:
        logger.warning("No training loss found in history; skipping combined plot.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(loss) + 1)

    # Plot Loss
    ax1.plot(epochs, loss, "b-", label="Training Loss", linewidth=2)
    if val_loss:
        ax1.plot(epochs, val_loss, "r-", label="Validation Loss", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss (MSE)", fontsize=12)
    ax1.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot MAE
    if mae:
        ax2.plot(epochs, mae, "b-", label="Training MAE", linewidth=2)
        if val_mae:
            ax2.plot(epochs, val_mae, "r-", label="Validation MAE", linewidth=2)
        ax2.set_xlabel("Epoch", fontsize=12)
        ax2.set_ylabel("MAE", fontsize=12)
        ax2.set_title("Mean Absolute Error", fontsize=14, fontweight="bold")
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Saved combined training curves to %s", save_path)

def train_model(
    city: str = "Delhi",
    days: int = None,  # None means use all available data from city_day.csv
    parameter: str = "pm25",  # Not used when using city_day.csv
    random_state: int = 42,
    epochs: int = 50,
    batch_size: int = 32,
) -> Tuple[keras.Model, MinMaxScaler]:
    """Train an LSTM model for AQI prediction."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get data
    data = get_data(city=city, days=days, parameter=parameter)
    data = data.sort_values("date").reset_index(drop=True)
    
    # Extract AQI values
    aqi_values = data["aqi"].values.reshape(-1, 1)
    
    # Scale the data to [0, 1] range (LSTM works better with normalized data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    aqi_scaled = scaler.fit_transform(aqi_values)
    
    # Create sequences
    X, y = create_sequences(aqi_scaled.flatten(), SEQUENCE_LENGTH)
    
    # Split into train/test (last 30 days for testing)
    test_size = 30
    if len(X) <= test_size:
        test_size = max(1, len(X) // 5)
    
    split_idx = len(X) - test_size
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Reshape for LSTM: (samples, timesteps, features)
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], N_FEATURES))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], N_FEATURES))
    
    logger.info(
        "Training data shape: X_train=%s, y_train=%s, X_test=%s, y_test=%s",
        X_train.shape,
        y_train.shape,
        X_test.shape,
        y_test.shape,
    )
    
    # Build LSTM model
    model = keras.Sequential(
        [
            layers.LSTM(50, activation="relu", return_sequences=True, input_shape=(SEQUENCE_LENGTH, N_FEATURES)),
            layers.Dropout(0.2),
            layers.LSTM(50, activation="relu", return_sequences=False),
            layers.Dropout(0.2),
            layers.Dense(25, activation="relu"),
            layers.Dense(1),
        ]
    )
    
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    
    # Add early stopping
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    
    # Train the model
    logger.info("Training LSTM model...")
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        callbacks=[early_stopping],
        verbose=1,
    )
    
    # Plot and save loss curves
    _plot_loss_curves(history, MODELS_DIR)
    
    # Make predictions
    train_pred = model.predict(X_train, verbose=0)
    test_pred = model.predict(X_test, verbose=0)
    
    # Inverse transform to get actual AQI values
    train_pred_actual = scaler.inverse_transform(train_pred)
    test_pred_actual = scaler.inverse_transform(test_pred)
    y_train_actual = scaler.inverse_transform(y_train.reshape(-1, 1))
    y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
    
    # Calculate metrics
    train_mae = mean_absolute_error(y_train_actual, train_pred_actual)
    train_rmse = mean_squared_error(y_train_actual, train_pred_actual, squared=False)
    test_mae = mean_absolute_error(y_test_actual, test_pred_actual)
    test_rmse = mean_squared_error(y_test_actual, test_pred_actual, squared=False)
    
    logger.info("Training - MAE: %.2f | RMSE: %.2f", train_mae, train_rmse)
    logger.info("Testing  - MAE: %.2f | RMSE: %.2f", test_mae, test_rmse)
    
    # Plot and save loss curves
    plot_loss_curve(history, MODELS_DIR / "loss_curve.png")
    plot_mae_curve(history, MODELS_DIR / "mae_curve.png")
    plot_combined_curves(history, MODELS_DIR / "training_curves.png")
    
    # Save model and scaler
    model.save(MODEL_PATH)
    joblib.dump(
        {
            "scaler": scaler,
            "sequence_length": SEQUENCE_LENGTH,
            "n_features": N_FEATURES,
        },
        SCALER_PATH,
    )
    logger.info("Saved LSTM model to %s and scaler metadata to %s", MODEL_PATH, SCALER_PATH)
    
    return model, scaler


if __name__ == "__main__":
    train_model()
