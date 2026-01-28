import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco_customer_churn.csv"

MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "churn_threshold.json"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found.")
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


def validate_raw_data(df: pd.DataFrame) -> None:
    required_cols = {"customerID", "Churn", "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in raw data: {sorted(missing)}")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    df["tenure_bucket"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"],
    )
    df["high_value_customer"] = (df["MonthlyCharges"] > 70).astype(int)
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


def load_or_create_processed_data() -> pd.DataFrame:
    if PROCESSED_DATA_PATH.exists():
        return pd.read_csv(PROCESSED_DATA_PATH)

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Training data not found. Expected data/raw/Telco-Customer-Churn.csv in the repository."
        )

    raw = pd.read_csv(RAW_DATA_PATH)
    validate_raw_data(raw)
    processed = preprocess_data(raw)

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(PROCESSED_DATA_PATH, index=False)
    return processed


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    num_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)

    if thresholds.size == 0:
        return 0.5

    best_idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best_idx])


def train_and_save_artifacts() -> tuple[Pipeline, float]:
    df = load_or_create_processed_data()
    if "Churn" not in df.columns:
        raise ValueError("Processed training data must include a 'Churn' column.")

    X = df.drop(columns=[c for c in ["customerID", "Churn"] if c in df.columns])
    y = df["Churn"]

    model = build_pipeline(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    threshold = tune_threshold(y.to_numpy(), oof_prob)
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold}, f, indent=2)

    return model, threshold


@st.cache_resource
def get_model_and_threshold() -> tuple[Pipeline, float]:
    if MODEL_PATH.exists():
        model = load_model()
        threshold = load_threshold()
        return model, threshold

    model, threshold = train_and_save_artifacts()
    return model, threshold


def score_dataframe(model, df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    drop_cols = [c for c in ["customerID", "Churn"] if c in df.columns]
    X = df.drop(columns=drop_cols) if drop_cols else df.copy()

    churn_prob = model.predict_proba(X)[:, 1]

    out = df.copy()
    out["churn_probability"] = churn_prob
    out["high_risk"] = (out["churn_probability"] >= threshold).astype(int)

    if "customerID" not in out.columns:
        out.insert(0, "customerID", range(1, len(out) + 1))

    cols = ["customerID", "churn_probability", "high_risk"]
    remaining = [c for c in out.columns if c not in cols]
    return out[cols + remaining]


st.set_page_config(page_title="Telco Churn Prediction", layout="wide")

st.title("Telco Customer Churn Prediction")

with st.sidebar:
    st.header("Model")
    st.write("If model artifacts are missing, the app will train a model using the dataset bundled in the repo.")

try:
    model, default_threshold = get_model_and_threshold()
except Exception as e:
    st.error(str(e))
    st.stop()

threshold = st.sidebar.slider(
    "High-risk threshold",
    min_value=0.0,
    max_value=1.0,
    value=float(default_threshold),
    step=0.01,
)

st.subheader("Upload data")
uploaded = st.file_uploader("Upload a CSV (processed dataset schema recommended)", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV to generate churn risk predictions.")
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception:
    st.error("Could not read the uploaded file as CSV.")
    st.stop()

if df.empty:
    st.warning("Uploaded CSV is empty.")
    st.stop()

st.write("Preview")
st.dataframe(df.head(20), use_container_width=True)

try:
    scored = score_dataframe(model, df, threshold=threshold)
except Exception as e:
    st.error(
        "Scoring failed. Make sure the uploaded CSV has the same columns/types used during training. "
        f"Details: {e}"
    )
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Rows scored", f"{len(scored)}")
col2.metric("High-risk %", f"{(scored['high_risk'].mean() * 100):.2f}%")
col3.metric("Threshold", f"{threshold:.2f}")

st.subheader("Predictions")
st.dataframe(
    scored[["customerID", "churn_probability", "high_risk"]].sort_values(
        "churn_probability", ascending=False
    ),
    use_container_width=True,
)

csv_bytes = scored.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download scored CSV",
    data=csv_bytes,
    file_name="high_risk_customers.csv",
    mime="text/csv",
)
