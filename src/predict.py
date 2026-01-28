import pandas as pd
from pathlib import Path
import joblib
import json

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "churn_threshold.json"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "reports" / "feature_importance.csv"
REPORT_PATH = BASE_DIR / "reports" / "churn_summary.md"

# Load artifacts
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found. Run train.py first.")
    return joblib.load(MODEL_PATH)


def load_threshold(default: float = 0.5) -> float:
    if not THRESHOLD_PATH.exists():
        return default

    with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)

    value = payload.get("threshold", default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_top_drivers(limit: int = 5) -> list[str]:
    if not FEATURE_IMPORTANCE_PATH.exists():
        return []

    df = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    if "feature" not in df.columns or "importance_mean" not in df.columns:
        return []

    df = df.sort_values("importance_mean", ascending=False)
    return df["feature"].head(limit).astype(str).tolist()

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Processed data not found. Run preprocess.py first.")
    return pd.read_csv(DATA_PATH)

# Prediction
def predict_churn(model, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    X = df.drop(columns=["customerID", "Churn"])

    churn_prob = model.predict_proba(X)[:, 1]

    df = df.copy()
    df["churn_probability"] = churn_prob
    df["high_risk"] = (df["churn_probability"] >= threshold).astype(int)

    return df

# Insights generation
def generate_insights(df: pd.DataFrame, threshold: float, top_drivers: list[str]) -> dict:
    insights = {}

    insights["total_customers"] = len(df)
    insights["high_risk_pct"] = round(df["high_risk"].mean() * 100, 2)
    insights["threshold"] = threshold

    # High-risk segment analysis
    contract_risk = (
        df.groupby("Contract")["high_risk"]
        .mean()
        .sort_values(ascending=False)
    )

    insights["highest_risk_contract"] = contract_risk.idxmax()

    insights["top_drivers"] = top_drivers

    return insights

# Report generation
def save_report(insights: dict):
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("# Customer Churn Automated Report\n\n")

        f.write(f"**Total Customers Analyzed:** {insights['total_customers']}\n\n")
        f.write(
            f"**High-Risk Customers:** {insights['high_risk_pct']}% predicted to churn\n\n"
        )
        f.write(f"**Threshold Used:** {insights['threshold']:.4f}\n\n")
        f.write(
            f"**Highest Risk Segment:** {insights['highest_risk_contract']}\n\n"
        )

        f.write("## Key Churn Drivers\n")
        if insights["top_drivers"]:
            for driver in insights["top_drivers"]:
                f.write(f"- {driver}\n")
        else:
            f.write("- N/A\n")

        f.write(
            "\n## Recommended Actions\n"
            "- Encourage customers to shift to long-term contracts\n"
            "- Offer loyalty benefits to high monthly charge customers\n"
            "- Proactively engage customers with low tenure\n"
        )

def save_predictions(df: pd.DataFrame):
    output_path = BASE_DIR / "outputs" / "high_risk_customers.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df_to_save = df[
        ["customerID", "churn_probability", "high_risk"]
    ].sort_values("churn_probability", ascending=False)

    df_to_save.to_csv(output_path, index=False)

    print(f"High-risk customer list saved at: {output_path}")

# Main pipeline
def main():
    print("Loading model and data...")
    model = load_model()
    threshold = load_threshold()
    df = load_data()

    print("Predicting churn risk...")
    df = predict_churn(model, df, threshold=threshold)

    print("Generating insights...")
    top_drivers = load_top_drivers()
    insights = generate_insights(df, threshold=threshold, top_drivers=top_drivers)

    save_report(insights)
    save_predictions(df)

    print("\nAutomated churn insights generated successfully.")
    print(f"Report saved at: {REPORT_PATH}")

if __name__ == "__main__":
    main()