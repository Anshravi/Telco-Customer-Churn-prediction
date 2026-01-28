# src/train.py

import pandas as pd
from pathlib import Path
import joblib
import json

import numpy as np

from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "cleaned_telco_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "churn_threshold.json"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "reports" / "feature_importance.csv"

def load_data():
    df = pd.read_csv(DATA_PATH)
    return df

def validate_processed_data(df: pd.DataFrame) -> None:
    required_cols = {"customerID", "Churn"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in processed data: {sorted(missing)}")

    if not set(df["Churn"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Processed target column 'Churn' must contain only 0/1.")


def build_pipeline(X: pd.DataFrame):
    num_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_features),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_features),
        ],
        remainder="drop",
    )

    model = Pipeline(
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

    return model


def tune_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)

    if thresholds.size == 0:
        return 0.5

    best_idx = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best_idx])

def main():
    print("📥 Loading data...")
    df = load_data()

    validate_processed_data(df)

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"]

    print("🔀 Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    print("⚙️ Building model pipeline...")
    model = build_pipeline(X)

    print("🧪 Cross-validating on training split...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_prob = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    cv_roc_auc = roc_auc_score(y_train, oof_prob)
    cv_pr_auc = average_precision_score(y_train, oof_prob)
    threshold = tune_threshold(y_train.to_numpy(), oof_prob)
    print(f"CV ROC-AUC: {cv_roc_auc:.4f}")
    print(f"CV PR-AUC: {cv_pr_auc:.4f}")
    print(f"Tuned threshold (max F1 on CV): {threshold:.4f}")

    print("🚀 Training model...")
    model.fit(X_train, y_train)

    print("📊 Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    y_pred_threshold = (y_prob >= threshold).astype(int)

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred_threshold))

    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"ROC-AUC: {roc_auc:.4f}")

    pr_auc = average_precision_score(y_test, y_prob)
    print(f"PR-AUC: {pr_auc:.4f}")

    print("🧠 Computing feature importance...")
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": X_test.columns,
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    with open(THRESHOLD_PATH, "w", encoding="utf-8") as f:
        json.dump({"threshold": threshold}, f, indent=2)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cv": {"roc_auc": float(cv_roc_auc), "pr_auc": float(cv_pr_auc)},
                "test": {"roc_auc": float(roc_auc), "pr_auc": float(pr_auc)},
                "threshold": float(threshold),
            },
            f,
            indent=2,
        )

    importance_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    print(f"\n✅ Model training completed & saved at: {MODEL_PATH}")

if __name__ == "__main__":
    main()