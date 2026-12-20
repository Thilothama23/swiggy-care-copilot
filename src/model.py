# Part B: Refund risk model
import pandas as pd, joblib, os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
INP = "data/processed/segmented.csv"
OUT = "models/refund_model.pkl"
def main():
    df = pd.read_csv(INP)
    target = "refund_requested" if "refund_requested" in df.columns else "refund_approved"
    feats = [c for c in ["avg_order_value_inr","orders_last_90d","customer_tenure_days","order_hour","is_weekend","is_night_order","segment"] if c in df.columns]
    X = df[feats].fillna(0)
    y = df[target].fillna(0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    m = RandomForestClassifier(n_estimators=100, random_state=42)
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    prob = m.predict_proba(X_test)[:,1]
    print("Accuracy:", accuracy_score(y_test, pred))
    print("ROC-AUC:", roc_auc_score(y_test, prob))
    print(classification_report(y_test, pred))
    os.makedirs("models", exist_ok=True)
    joblib.dump(m, OUT)
    print("Saved to", OUT)
if __name__ == "__main__":
    main()