

import pandas as pd
import numpy as np
import os


BASE_DIR      = os.path.dirname(os.path.abspath(__file__))
RAW_FILENAME  = os.path.join(BASE_DIR, "Data Morocco.xlsx")
SHEET_NAME    = "Marrakech"            # Only Marrakech is in kW (others are in Amperes)
TARGET_COLUMN = "Global_active_power"  # Renamed from Marrakech column for consistency
DATETIME_COL  = "datetime"
RESAMPLE_FREQ = "h"                    # Resample from 30-min to hourly


#  LOAD RAW DATA
def load_raw_data(filepath: str = RAW_FILENAME) -> pd.DataFrame:
    
    df = pd.read_excel(
        filepath,
        sheet_name=SHEET_NAME,
        engine="openpyxl"
    )

    print(f" Loaded raw data   → {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"    Columns: {list(df.columns)}")
    return df



#  Combines Date + Time into a single datetime index

def parse_datetime(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()

    datetime_col = None
    for col in df.columns:
        if df[col].dtype == "object" or pd.api.types.is_datetime64_any_dtype(df[col]):
            try:
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().sum() > len(df) * 0.9:
                    datetime_col = col
                    break
            except Exception:
                continue

    if datetime_col is None:
        raise ValueError("No datetime column found. Check the Excel sheet structure.")

    df[DATETIME_COL] = pd.to_datetime(df[datetime_col], errors="coerce")


    invalid = df[DATETIME_COL].isna().sum()
    if invalid > 0:
        print(f" Dropped {invalid:,} rows with unparseable timestamps")

    df = df.dropna(subset=[DATETIME_COL])
    df = df.set_index(DATETIME_COL)
    df.index.name = DATETIME_COL


    if datetime_col in df.columns:
        df = df.drop(columns=[datetime_col])

    print(f" Datetime index set → {df.index.min()}  to  {df.index.max()}")
    return df



#  SELECT & RENAME TARGET COLUMN
def select_target(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found in the Marrakech sheet.")


    power_col = numeric_cols[0]
    df = df[[power_col]].rename(columns={power_col: TARGET_COLUMN})

    print(f" Target column     → '{power_col}' renamed to '{TARGET_COLUMN}'")
    return df



# HANDLE MISSING VALUES
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    before = df[TARGET_COLUMN].isna().sum()

    
    df[TARGET_COLUMN] = df[TARGET_COLUMN].ffill(limit=3)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].interpolate(method="linear", limit_direction="both")
    df = df.dropna(subset=[TARGET_COLUMN])

    after = df[TARGET_COLUMN].isna().sum()
    print(f" Missing values     → before: {before:,}   after: {after}")
    return df


#  Resample from 1-minute to 1-hour using mean
def resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    
    df_hourly = df[[TARGET_COLUMN]].resample(RESAMPLE_FREQ).mean()
    df_hourly = df_hourly.dropna()

    print(f" Resampled to hourly → {df_hourly.shape[0]:,} hourly records")
    return df_hourly


# REMOVE OUTLIERS (IQR method)
def remove_outliers(df: pd.DataFrame, column: str = TARGET_COLUMN) -> pd.DataFrame:
    
    df = df.copy()
    q1    = df[column].quantile(0.25)
    q3    = df[column].quantile(0.75)
    iqr   = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask  = (df[column] < lower) | (df[column] > upper)
    count = mask.sum()
    df.loc[mask, column] = np.nan
    df[column] = df[column].interpolate(method="linear")

    print(f"Outliers removed   → {count:,} values replaced & interpolated")
    return df


# VALIDATE DATA (function is for checking only)
def validate_data(df: pd.DataFrame) -> None:

    print("\n Validation Report ")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Column '{TARGET_COLUMN}' not found!")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index is not a DatetimeIndex!")

    dups = df.index.duplicated().sum()
    print(f"   Duplicate timestamps : {dups}")

    nan_ratio = df[TARGET_COLUMN].isna().mean() * 100
    print(f"   NaN ratio            : {nan_ratio:.2f}%")
    print(f"   Min value (kW)       : {df[TARGET_COLUMN].min():.4f}")
    print(f"   Max value (kW)       : {df[TARGET_COLUMN].max():.4f}")
    print(f"   Mean value (kW)      : {df[TARGET_COLUMN].mean():.4f}")
    print(f"   Time range           : {df.index.min()}  →  {df.index.max()}")
    print(f"   Total records        : {len(df):,}")

