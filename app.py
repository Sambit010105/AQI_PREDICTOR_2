"""FastAPI backend for the Siliguri AQI prototype."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from train_aqi_model import (
    AQI_LAGS,
    ARTIFACTS,
    DATA_PATH,
    POLLUTANTS,
    POLLUTANT_LAGS,
    aqi_category,
    load_hourly_data,
    predict as predict_with_model,
)


ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
MODEL_PATH = ARTIFACTS / "aqi_ridge_model.json"

app = FastAPI(
    title="Siliguri AQI Predictor",
    description="Historical AQI dashboard and one-hour-ahead prototype forecast.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

data = load_hourly_data(DATA_PATH)
model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def feature_frame():
    """Build features in the exact order used to train the saved model."""
    import pandas as pd

    frame = pd.DataFrame(index=data.index)
    for name in POLLUTANTS:
        frame[f"{name}_now"] = data[name]
        for lag in POLLUTANT_LAGS:
            frame[f"{name}_lag{lag}"] = data[name].shift(lag)
    frame["AQI_now"] = data["AQI"]
    for lag in AQI_LAGS:
        frame[f"AQI_lag{lag}"] = data["AQI"].shift(lag)
    hour = data.index.hour.to_numpy()
    weekday = data.index.dayofweek.to_numpy()
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    frame["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    return frame


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "Siliguri AQI Predictor"}


@app.get("/api/summary")
def summary():
    valid = data["AQI"].dropna()
    return {
        "city": "Siliguri",
        "period_start": data.index.min().isoformat(),
        "period_end": data.index.max().isoformat(),
        "hourly_rows": int(len(data)),
        "hours_with_aqi": int(data["AQI"].notna().sum()),
        "latest_measured_aqi": float(valid.iloc[-1]),
        "latest_category": aqi_category(float(valid.iloc[-1])),
        "latest_measured_at": valid.index[-1].isoformat(),
        "forecast_scope": "Historical April 2025 prototype; not live monitoring.",
    }


@app.get("/api/history")
def history(hours: int = Query(default=168, ge=24, le=720)):
    recent = data.tail(hours)
    items = []
    for timestamp, row in recent.iterrows():
        aqi = row["AQI"]
        items.append({
            "timestamp": timestamp.isoformat(),
            "aqi": None if np.isnan(aqi) else float(aqi),
            "category": None if np.isnan(aqi) else aqi_category(float(aqi)),
            "pollutants": {
                name: (None if np.isnan(row[name]) else float(row[name]))
                for name in POLLUTANTS
            },
        })
    return {"city": "Siliguri", "hours": hours, "items": items}


@app.get("/api/predict/next-hour")
def next_hour_prediction():
    import pandas as pd

    features = feature_frame()[model["feature_names"]]
    latest = features.iloc[[-1]].to_numpy(dtype=float)
    value = float(predict_with_model(latest, model)[0])
    forecast_for = data.index[-1] + pd.Timedelta(hours=1)
    return {
        "city": "Siliguri",
        "forecast_for": forecast_for.isoformat(),
        "predicted_aqi": round(value, 2),
        "category": aqi_category(value),
        "model": model["model"],
        "based_on": data.index[-1].isoformat(),
        "notice": "This is an extrapolation from one month of historical data, not a live AQI reading.",
    }


@app.get("/api/metrics")
def metrics():
    path = ARTIFACTS / "metrics_and_latest_forecast.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Model metrics are missing. Run train_aqi_model.py first.")
    return json.loads(path.read_text(encoding="utf-8"))
