"""Train and evaluate a next-hour AQI ridge-regression model.

This project intentionally uses only pandas and numpy so it can run in the
bundled Python environment without scikit-learn. Run from this folder:

    python train_aqi_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Siliguri_AQI_2025_Sheet - April.csv"
ARTIFACTS = ROOT / "model_artifacts"
POLLUTANTS = ["PM2.5", "PM10", "NO2", "NH3", "CO", "SO2", "O3"]
AQI_LAGS = [1, 2, 3, 6, 12, 24]
POLLUTANT_LAGS = [1, 3, 6, 12, 24]
ALPHA = 10.0


def load_hourly_data(path: Path) -> pd.DataFrame:
    """Read the formatted sheet, dropping separator rows and preserving gaps."""
    raw = pd.read_csv(path, dtype=str)
    raw["DATE"] = raw["DATE"].ffill()
    raw = raw.loc[raw["TIME"].notna()].copy()  # blank spacer rows in source
    raw["timestamp"] = pd.to_datetime(
        raw["DATE"].str.strip() + " " + raw["TIME"].str.strip(),
        format="%d/%m/%Y %I:%M %p",
        errors="coerce",
    )
    raw = raw.loc[raw["timestamp"].notna()].copy()
    for column in POLLUTANTS + ["AQI"]:
        raw[column] = pd.to_numeric(raw[column].replace({"-": np.nan, "": np.nan}), errors="coerce")
    raw = raw.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")
    return raw[POLLUTANTS + ["AQI", "AQI_Bucket"]]


def make_supervised(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Use current and past observations to predict AQI exactly one hour later."""
    features = pd.DataFrame(index=data.index)
    for name in POLLUTANTS:
        features[f"{name}_now"] = data[name]
        for lag in POLLUTANT_LAGS:
            features[f"{name}_lag{lag}"] = data[name].shift(lag)
    features["AQI_now"] = data["AQI"]
    for lag in AQI_LAGS:
        features[f"AQI_lag{lag}"] = data["AQI"].shift(lag)

    hour = data.index.hour.to_numpy()
    day_of_week = data.index.dayofweek.to_numpy()
    features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    # Shift the target back so row t contains the AQI at t+1. Only adjacent,
    # truly hourly timestamps are retained; missing labels stay missing.
    target = data["AQI"].shift(-1).rename("AQI_next_hour")
    next_time = pd.Series(data.index, index=data.index).shift(-1)
    adjacent = (next_time - pd.Series(data.index, index=data.index)) == pd.Timedelta(hours=1)
    mask = adjacent & target.notna()
    return features.loc[mask], target.loc[mask], pd.Series(data.index, index=data.index).shift(-1).loc[mask]


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit standardized L2 regression using numpy's stable linear solver."""
    medians = np.nanmedian(x, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    x = np.where(np.isfinite(x), x, medians)
    means = x.mean(axis=0)
    scales = x.std(axis=0)
    scales = np.where(scales < 1e-12, 1.0, scales)
    z = (x - means) / scales
    y_mean = float(y.mean())
    centered_y = y - y_mean
    weights = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ centered_y)
    return weights, medians, means, scales, y_mean


def predict(x: np.ndarray, params: dict) -> np.ndarray:
    x = np.where(np.isfinite(x), x, np.asarray(params["medians"]))
    z = (x - np.asarray(params["means"])) / np.asarray(params["scales"])
    return np.clip(z @ np.asarray(params["weights"]) + params["y_mean"], 0, 500)


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    errors = predicted - actual
    return {
        "MAE": round(float(np.mean(np.abs(errors))), 3),
        "RMSE": round(float(np.sqrt(np.mean(errors**2))), 3),
    }


def aqi_category(value: float) -> str:
    if value <= 50:
        return "Good"
    if value <= 100:
        return "Satisfactory"
    if value <= 200:
        return "Moderate"
    if value <= 300:
        return "Poor"
    if value <= 400:
        return "Very Poor"
    return "Severe"


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    data = load_hourly_data(DATA_PATH)
    features, target, target_times = make_supervised(data)
    if len(features) < 100:
        raise ValueError(f"Only {len(features)} usable next-hour examples; need at least 100.")

    # Chronological 80/20 split; no future rows enter preprocessing or fitting.
    cutoff = data.index[int(len(data) * 0.8)]
    train_mask = target_times < cutoff
    test_mask = ~train_mask
    x_train, y_train = features.loc[train_mask].to_numpy(float), target.loc[train_mask].to_numpy(float)
    x_test, y_test = features.loc[test_mask].to_numpy(float), target.loc[test_mask].to_numpy(float)
    feature_names = list(features.columns)

    weights, medians, means, scales, y_mean = fit_ridge(x_train, y_train, ALPHA)
    holdout = {
        "Ridge regression": metrics(y_test, predict(x_test, {
            "weights": weights, "medians": medians, "means": means,
            "scales": scales, "y_mean": y_mean,
        })),
        "Persistence baseline": metrics(y_test, features.loc[test_mask, "AQI_now"].fillna(y_train.mean()).to_numpy(float)),
    }
    results = pd.DataFrame({
        "timestamp": target_times.loc[test_mask].to_numpy(),
        "actual_AQI": y_test,
        "predicted_AQI": predict(x_test, {
            "weights": weights, "medians": medians, "means": means,
            "scales": scales, "y_mean": y_mean,
        }),
        "persistence_AQI": features.loc[test_mask, "AQI_now"].fillna(y_train.mean()).to_numpy(float),
    })
    results["predicted_category"] = results["predicted_AQI"].map(aqi_category)
    results.to_csv(ARTIFACTS / "holdout_predictions.csv", index=False)

    # Refit on all labeled examples for the saved model used for future inference.
    all_x, all_y = features.to_numpy(float), target.to_numpy(float)
    weights, medians, means, scales, y_mean = fit_ridge(all_x, all_y, ALPHA)
    params = {
        "model": "standardized_ridge_regression",
        "target": "AQI one hour ahead",
        "alpha": ALPHA,
        "feature_names": feature_names,
        "weights": weights.tolist(),
        "medians": medians.tolist(),
        "means": means.tolist(),
        "scales": scales.tolist(),
        "y_mean": y_mean,
        "training_examples": int(len(all_y)),
        "training_period_start": str(data.index.min()),
        "training_period_end": str(data.index.max()),
        "note": "Small, single-city, one-month prototype; forecast performance may not generalize to other months or cities.",
    }
    (ARTIFACTS / "aqi_ridge_model.json").write_text(json.dumps(params, indent=2), encoding="utf-8")

    # The next-hour forecast for the latest hour with usable input features.
    latest_features = pd.DataFrame(index=data.index)
    for name in POLLUTANTS:
        latest_features[f"{name}_now"] = data[name]
        for lag in POLLUTANT_LAGS:
            latest_features[f"{name}_lag{lag}"] = data[name].shift(lag)
    latest_features["AQI_now"] = data["AQI"]
    for lag in AQI_LAGS:
        latest_features[f"AQI_lag{lag}"] = data["AQI"].shift(lag)
    hour = data.index.hour.to_numpy()
    weekday = data.index.dayofweek.to_numpy()
    latest_features["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    latest_features["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    latest_features["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    latest_features["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    latest_row = latest_features[feature_names].iloc[[-1]].to_numpy(float)
    forecast = float(predict(latest_row, params)[0])
    forecast_timestamp = data.index[-1] + pd.Timedelta(hours=1)

    summary = {
        "city": "Siliguri",
        "data_rows_after_cleaning": int(len(data)),
        "hourly_rows_with_AQI": int(data["AQI"].notna().sum()),
        "usable_next_hour_examples": int(len(features)),
        "train_examples": int(train_mask.sum()),
        "holdout_examples": int(test_mask.sum()),
        "chronological_cutoff": str(cutoff),
        "holdout_metrics": holdout,
        "latest_hour_in_source": str(data.index[-1]),
        "forecast_for": str(forecast_timestamp),
        "forecast_AQI": round(forecast, 2),
        "forecast_category": aqi_category(forecast),
        "caveat": "Forecast beyond April is an extrapolation from one month of historical hourly data, not a live AQI reading.",
    }
    (ARTIFACTS / "metrics_and_latest_forecast.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
