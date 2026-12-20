import joblib
import pandas as pd
import numpy as np
import os

MODEL_PATH = "models/model_v2.pkl"

def main():
    model = joblib.load(MODEL_PATH)
    cols = list(model.feature_names_in_)
    np.random.seed(42)
    df = pd.DataFrame({
        "order_value_inr": np.random.randint(100, 1500, 1000),
        "restaurant_rating": np.random.uniform(2.5, 5.0, 1000),
        "actual_delivery_min": np.random.randint(20, 90, 1000),
        "promised_eta_min": 45,
        "delay_min": np.random.randint(0, 30, 1000),
    })
    print(f"Simulating {len(df)} synthetic orders")
    X = pd.DataFrame(0, index=df.index, columns=cols)
    for c in cols:
        if c in df.columns:
            X[c] = df[c]
    X = X.fillna(0)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    flag_rate = (preds == 1).mean() * 100
    high_risk = (probs >= 0.7).mean() * 100
    avg_prob = probs.mean()
    report = f"""# Deployment Simulation Report

## Summary
- Total orders simulated: {len(df)}
- Model: {MODEL_PATH}
- Threshold: 0.5

## Results
- Average refund probability: {avg_prob:.4f}
- FLAG rate (>=0.5): {flag_rate:.2f}%
- High-risk rate (>=0.7): {high_risk:.2f}%
- Auto-approve rate (<0.5): {100-flag_rate:.2f}%

## Policy Applied
- Probability >= 0.7: Auto-reject / manual review
- Probability 0.5 - 0.7: Manual review
- Probability < 0.5: Auto-approve refund

## Recommendation
- If FLAG rate > 30%, review threshold - too many manual reviews.
- If FLAG rate < 5%, check if model is under-flagging.
- Monitor FLAG rate weekly after deployment.
- Keep human-in-the-loop for all FLAG cases.

## Risk Note
See docs/model_risk.md for leakage, drift and fairness risks.
"""
    os.makedirs("reports", exist_ok=True)
    with open("reports/deployment_report.md", "w") as f:
        f.write(report)
    print(report)
    print("Saved to reports/deployment_report.md")

if __name__ == "__main__":
    main()