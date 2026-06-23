import os
import numpy as np
import pandas as pd

from data_pipeline import execute_pipeline

# ARIMA from statsmodels
from statsmodels.tsa.arima.model import ARIMA

# Metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def train_arima(y_train: pd.Series, order=(2, 1, 2)):
    """
    Train ARIMA model on a univariate time series.
    order = (p, d, q)
    """
    model = ARIMA(y_train, order=order, enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit()
    return fitted


def forecast_arima(fitted_model, steps: int) -> np.ndarray:
    """
    Forecast 'steps' ahead.
    """
    preds = fitted_model.forecast(steps=steps)
    return np.asarray(preds)


def build_results_df(test_index, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "timestamp": test_index,
            "y_true": y_true,
            "y_pred": y_pred,
        }
    )
    df["abs_error"] = (df["y_true"] - df["y_pred"]).abs()
    return df


def main():
    # 1) Get Train/Test from pipeline (already cleaned + hourly + features)
    train, test, _ = execute_pipeline()

    # 2) Extract target only
    y_train = train["Global_active_power"].astype(float)
    y_test = test["Global_active_power"].astype(float)

    y_train.index = pd.to_datetime(y_train.index)
    y_test.index = pd.to_datetime(y_test.index)

    y_train = y_train.asfreq("h")
    y_test = y_test.asfreq("h")

    y_train = y_train.interpolate(method="time")
    y_test = y_test.interpolate(method="time")

    # Safety: ensure no NaNs
    y_train = y_train.dropna()
    y_test = y_test.dropna()

    # 3) Train ARIMA
    # NOTE: You can tune this order later (p,d,q). Start simple for Phase 2.
    order = (2, 1, 2)
    print(f"\nTraining ARIMA with order={order} on {len(y_train):,} points...")
    fitted = train_arima(y_train, order=order)

    print("\nARIMA summary (short):")
    print(f"  AIC: {fitted.aic:.2f}")
    print(f"  BIC: {fitted.bic:.2f}")

    # 4) Forecast
    steps = len(y_test)
    print(f"\nForecasting next {steps:,} steps (same as test length)...")
    y_pred = forecast_arima(fitted, steps=steps)

    # 5) Evaluate (MAE main, RMSE secondary)
    mae = mean_absolute_error(y_test.values, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test.values, y_pred))

    print("\nEvaluation:")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")

    # 6) Save outputs
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    ensure_dir(out_dir)

    results_df = build_results_df(test.index, y_test.values, y_pred)
    out_csv = os.path.join(out_dir, "predictions_arima.csv")
    results_df.to_csv(out_csv, index=False)

    out_metrics = os.path.join(out_dir, "metrics_arima.txt")
    with open(out_metrics, "w", encoding="utf-8") as f:
        f.write(f"ARIMA order: {order}\n")
        f.write(f"Train points: {len(y_train)}\n")
        f.write(f"Test points: {len(y_test)}\n")
        f.write(f"MAE: {mae:.6f}\n")
        f.write(f"RMSE: {rmse:.6f}\n")
        f.write(f"AIC: {fitted.aic:.6f}\n")
        f.write(f"BIC: {fitted.bic:.6f}\n")

    print(f"\nSaved predictions to: {out_csv}")
    print(f"Saved metrics to:     {out_metrics}")


if __name__ == "__main__":
    main()