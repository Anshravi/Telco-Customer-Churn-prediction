# src/preprocess.py

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco_customer_churn.csv"


def load_data():
    return pd.read_csv(RAW_DATA_PATH)


def validate_raw_data(df: pd.DataFrame) -> None:
    required_cols = {"customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in raw data: {sorted(missing)}")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Fix TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Feature Engineering
    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]
    )

    df["high_value_customer"] = (df["MonthlyCharges"] > 70).astype(int)

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def save_processed_data(df: pd.DataFrame):
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)


def main():
    df = load_data()
    validate_raw_data(df)
    df = preprocess_data(df)
    save_processed_data(df)
    print("✅ Data preprocessing completed.")


if __name__ == "__main__":
    main()