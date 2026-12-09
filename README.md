# Siliguri AQI prediction prototype

This project trains a **one-hour-ahead AQI regression model** from the supplied April 2025 Siliguri hourly dataset and serves it through a FastAPI dashboard.

## What it does

- Reads the hourly CSV, carries each date down across its hourly rows, and removes blank separator rows.
- Interprets `-` as a missing reading; it does not invent target AQI labels for those hours.
- Builds time-ordered features from the current hour and previous pollutant/AQI values, plus hour-of-day and weekday cycles.
- Evaluates standardized ridge regression against a persistence baseline on the final 20% of the timeline.
- Refits on all labeled examples and saves the trained model and one next-hour extrapolation.

## Run

Requires Python 3 with `numpy` and `pandas`:

```powershell
python train_aqi_model.py
```

Outputs are written to `model_artifacts/`:

- `aqi_ridge_model.json` — fitted preprocessing values and regression coefficients.
- `metrics_and_latest_forecast.json` — chronological holdout metrics and forecast metadata.
- `holdout_predictions.csv` — actual, predicted and persistence AQI for the holdout.

## Start the API and web dashboard

Install the Python dependencies once, then launch Uvicorn from this folder:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload --port 8765
```

Open `http://127.0.0.1:8765` for the dashboard and `http://127.0.0.1:8765/docs` for the API documentation. The dashboard is served by FastAPI and reads the trained model and CSV locally. Current endpoints are `/api/health`, `/api/summary`, `/api/history`, `/api/predict/next-hour`, and `/api/metrics`.

## Current chronological holdout result

The final 144 labeled next-hour examples (after a cutoff at 25 April 2025) gave:

| Method | MAE | RMSE |
| --- | ---: | ---: |
| Ridge regression | 11.402 | 13.916 |
| Carry current AQI forward | 4.750 | 6.880 |

The simple persistence forecast performs better on this split. Keep it as the benchmark, and do not claim the ridge model improves accuracy. The model is still a useful end-to-end implementation and comparison for the project; additional months, cities, and carefully tuned sequence models are needed to establish a stronger result.

## Scope and limitations

The dataset covers one city and one month. It is suitable for a working project prototype and code demonstration, but not for claiming a reliable year-round forecast or generalization to other Indian cities. The saved forecast beyond April 2025 is a model extrapolation, not a live reading. For a stronger final-year result, add several months or years for multiple cities, include meteorological features, and use a chronological split by date. AQI categories in the prediction output use the standard India AQI bands; the input file's own AQI and bucket values are retained as the training labels.

# AQI_PREDICTOR_2
