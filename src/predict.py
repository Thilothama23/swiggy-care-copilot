import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join("models", "refund_model.pkl")
RISK_THRESHOLD = 0.2  # python src/train.py print pannura cheapest threshold-ku maaththungal


def load_model(path: str = MODEL_PATH) -> dict:
    return joblib.load(path)


def predict_refund_risk(order_features_df: pd.DataFrame, model_bundle: dict | None = None) -> dict:
    if model_bundle is None:
        model_bundle = load_model()

    model = model_bundle["model"]
    feature_cols = model_bundle["feature_cols"]
    threshold = model_bundle.get("risk_threshold", RISK_THRESHOLD)

    df = order_features_df.copy()
    if "segment" in df.columns:
        df = pd.get_dummies(df, columns=["segment"], prefix="seg", dtype=int)

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].astype(float)
    prob = float(model.predict_proba(X)[0, 1])
    return {
        "refund_probability": round(prob, 4),
        "risk_flag": bool(prob >= threshold),
        "threshold": float(threshold),
    }