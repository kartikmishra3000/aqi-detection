import pandas as pd

from src.features import create_features, time_series_train_test_split


def _build_sample_df(length: int = 60) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=length, freq="D"),
            "aqi": [100 + i * 0.5 for i in range(length)],
        }
    )


def test_create_features_shape_and_columns() -> None:
    df = _build_sample_df()
    n_lags = 5
    features = create_features(df, n_lags=n_lags)
    expected_rows = len(df) - n_lags - 1
    assert len(features) == expected_rows
    for lag in range(1, n_lags + 1):
        assert f"lag_{lag}" in features.columns
    assert "rolling_mean_7" in features.columns
    assert "rolling_std_7" in features.columns
    assert "target" in features.columns


def test_time_series_split_order() -> None:
    df = create_features(_build_sample_df(), n_lags=5)
    X_train, X_test, y_train, y_test = time_series_train_test_split(df, test_size=10)
    assert len(X_test) == 10
    assert y_train.index.max() < y_test.index.min()

