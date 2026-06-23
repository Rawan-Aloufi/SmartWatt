
from data_loader import (
    load_raw_data,
    parse_datetime,
    select_target,
    handle_missing,
    resample_hourly,
    remove_outliers,
    validate_data,
)
from feature_engineering import build_features


# RUN 
def execute_pipeline():
    

    #  Clean & Prepare Raw Data 
    df = load_raw_data()
    df = parse_datetime(df)
    df = select_target(df)
    df = handle_missing(df)
    df = resample_hourly(df)
    df = remove_outliers(df)
    validate_data(df)

    # Features 
    train, test, scaler_params = build_features(df)

    print(" Data is ready ")
    print(f"  Train : {len(train):,} rows")
    print(f"  Test  : {len(test):,} rows")

    return train, test, scaler_params



if __name__ == "__main__":
    train, test, scaler_params = execute_pipeline()
    print("Train sample:")
    print(train.head(5).to_string())
    print("\nTest sample:")
    print(test.head(5).to_string())
