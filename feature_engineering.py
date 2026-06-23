
import pandas as pd
import numpy as np
from data_loader import TARGET_COLUMN



# PEAK HOURS 
PEAK_HOURS = list(range(12, 17)) + list(range(20, 24))   # 12:00–16:59  and  20:00–23:59



# TIME-BASED FEATURES

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:

    df = df.copy()
    df["hour"]         = df.index.hour
    df["day_of_week"]  = df.index.dayofweek
    df["is_weekend"]   = (df.index.dayofweek >= 4).astype(int)
    df["month"]        = df.index.month
    df["is_peak_hour"] = df["hour"].isin(PEAK_HOURS).astype(int)
    df["day_of_year"]  = df.index.dayofyear
    return df



#  LAG FEATURES

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    df["lag_1h"]   = df[TARGET_COLUMN].shift(1)      # consumption 1 hour ago
    df["lag_24h"]  = df[TARGET_COLUMN].shift(24)      # same hour yesterday
    df["lag_168h"] = df[TARGET_COLUMN].shift(168)     # same hour last week
    return df



# ROLLING STATISTICS
def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    df["rolling_mean_3h"]  = df[TARGET_COLUMN].rolling(window=3,  min_periods=1).mean()   # average of last 3 hours
    df["rolling_mean_24h"] = df[TARGET_COLUMN].rolling(window=24, min_periods=1).mean()    # average of last 24 hours
    df["rolling_std_24h"]  = df[TARGET_COLUMN].rolling(window=24, min_periods=1).std().fillna(0)  # std deviation of last 24 hours (volatility)
    return df



# Min-Max scaling
def normalize(df: pd.DataFrame, columns: list = None) -> tuple[pd.DataFrame, dict]:
    
    df = df.copy()

    if columns is None:
        
        columns = [c for c in df.select_dtypes(include=np.number).columns
                   if c != TARGET_COLUMN]

    scaler_params = {}
    for col in columns:
        col_min = df[col].min()
        col_max = df[col].max()
        col_range = col_max - col_min

        if col_range == 0:
            df[col] = 0.0
        else:
            df[col] = (df[col] - col_min) / col_range

        scaler_params[col] = {"min": col_min, "max": col_max}

    print(f"Normalized {len(columns)} feature columns (Min-Max)")
    return df, scaler_params



#  TRAIN / TEST SPLIT
def train_test_split_ts(df: pd.DataFrame, test_days: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    
    split_point = df.index.max() - pd.Timedelta(days=test_days)
    train = df[df.index <= split_point]
    test  = df[df.index >  split_point]

    print(f"Train/Test split")
    print(f"    Train : {train.index.min().date()} → {train.index.max().date()}  ({len(train):,} rows)")
    print(f"    Test  : {test.index.min().date()}  → {test.index.max().date()}   ({len(test):,} rows)")
    return train, test



#  FEATURE 
def build_features(df: pd.DataFrame, normalize_features: bool = True) -> tuple:
    
    print("\n Feature Engineering ")
    df = add_time_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    
    rows_before = len(df)
    df = df.dropna()
    print(f"Dropped {rows_before - len(df)} rows after lag features (expected ~168)")

    scaler_params = {}
    if normalize_features:
        df, scaler_params = normalize(df)

    train, test = train_test_split_ts(df)
    return train, test, scaler_params




