#from future import annotations
import os
import pandas as pd


# ============== Config ==============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_PATH = os.path.join(BASE_DIR, "outputs", "predictions_arima.csv")
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs", "predictions_with_recommendations.csv")

# If your column names differ, adjust here:
TIME_COL_CANDIDATES = ["timestamp", "DateTime", "datetime", "time"]
TRUE_COL_CANDIDATES = ["y_true", "actual", "true", "Global_active_power", "target"]
PRED_COL_CANDIDATES = ["y_pred", "pred", "forecast", "prediction"]

# Threshold settings (tweakable)
# We'll compute a dynamic threshold from training distribution if possible.
DEFAULT_HIGH_QUANTILE = 0.90   # high usage threshold based on predictions
DEFAULT_SPIKE_FACTOR = 1.30    # spike if current prediction > rolling_mean * factor
ROLLING_WINDOW = 24            # 24 hours rolling stats for spike detection

# Peak hours (can be adjusted)
PEAK_HOURS = set([12, 13, 14, 15, 16, 17, 18, 19, 20, 21])


def _pick_column(df: pd.DataFrame, candidates: list[str], required: bool = True) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise KeyError(f"Could not find any of these columns in CSV: {candidates}. "
                       f"Available columns: {list(df.columns)}")
    return None


def load_predictions(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    df = pd.read_csv(path)

    # Identify columns
    time_col = _pick_column(df, TIME_COL_CANDIDATES, required=False)
    true_col = _pick_column(df, TRUE_COL_CANDIDATES, required=False)
    pred_col = _pick_column(df, PRED_COL_CANDIDATES, required=True)

    # If time column exists, parse it
    if time_col is not None:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
        # If parsing succeeds, sort by time
        if df[time_col].notna().any():
            df = df.sort_values(time_col).reset_index(drop=True)
            df["hour"] = df[time_col].dt.hour
        else:
            # Fallback: no valid timestamps
            time_col = None
            df["hour"] = pd.NA
    else:
        df["hour"] = pd.NA

    # Standardize column names (for downstream ease)
    # Keep original columns too, but add standardized ones.
    df["y_pred"] = df[pred_col]
    if true_col is not None:
        df["y_true"] = df[true_col]
        df["abs_error"] = (df["y_true"] - df["y_pred"]).abs()
    else:
        df["y_true"] = pd.NA
        df["abs_error"] = pd.NA

    return df


def build_rules(df: pd.DataFrame) -> pd.DataFrame:
    # Dynamic threshold based on predictions distribution
    high_threshold = float(df["y_pred"].quantile(DEFAULT_HIGH_QUANTILE))
    # Rolling mean for spike detection
    df["pred_roll_mean"] = df["y_pred"].rolling(ROLLING_WINDOW, min_periods=3).mean()

    alerts = []
    recs = []

    for i, row in df.iterrows():
        pred = float(row["y_pred"])
        hour = row["hour"]
        roll_mean = row["pred_roll_mean"]

        # ----- Rule 1: High consumption forecast -----
        is_high = pred >= high_threshold

        # ----- Rule 2: Peak hour + high forecast -----
        is_peak = False
        if pd.notna(hour):
            is_peak = int(hour) in PEAK_HOURS

        # ----- Rule 3: Spike / abnormal pattern -----
        is_spike = False
        if pd.notna(roll_mean) and roll_mean > 0:
            is_spike = pred > (float(roll_mean) * DEFAULT_SPIKE_FACTOR)

        # ----- Construct alert label -----
        if is_spike and is_high:
            alert = "HIGH & ABNORMAL"
        elif is_high and is_peak:
            alert = "HIGH (PEAK HOUR)"
        elif is_high:
            alert = "HIGH"
        elif is_spike:
            alert = "ABNORMAL"
        else:
            alert = "NORMAL"

        # ----- Recommendations -----
        # Keep them short and actionable.
        recommendation_parts = []

        if alert == "NORMAL":
            recommendation_parts.append("Usage forecast is within normal range. Keep current habits.")
        else:
            if is_high:
                recommendation_parts.append("Forecasted usage is high. Consider reducing non-essential loads.")
            if is_peak and is_high:
                recommendation_parts.append("Peak-hour high usage: shift heavy appliances to off-peak hours.")
            if is_spike:
                recommendation_parts.append("Unusual spike detected: check for abnormal device usage or faults.")
            recommendation_parts.append("Monitor dashboard for updated insights.")

        recommendation = " ".join(recommendation_parts)

        alerts.append(alert)
        recs.append(recommendation)

    df["alert"] = alerts
    df["recommendation"] = recs

    # Optional: a numeric risk score (simple)
    df["risk_score"] = 0
    df.loc[df["alert"] == "ABNORMAL", "risk_score"] = 2
    df.loc[df["alert"] == "HIGH", "risk_score"] = 2
    df.loc[df["alert"] == "HIGH (PEAK HOUR)", "risk_score"] = 3
    df.loc[df["alert"] == "HIGH & ABNORMAL", "risk_score"] = 4

    # Clean up helper columns if you don't want them in final CSV
    # Keep pred_roll_mean because it can be useful in dashboard.
    return df


def save_output(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved recommendations file to: {path}")


def main() -> None:
    df = load_predictions(INPUT_PATH)
    df = build_rules(df)
    save_output(df, OUTPUT_PATH)

    # Print quick summary
    print("\nRecommendation summary:")
    print(df["alert"].value_counts(dropna=False))


if __name__ == "__main__":
    main()