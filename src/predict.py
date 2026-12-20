import joblib
import pandas as pd
import os

MODEL_PATH = "models/model_v2.pkl"
THRESHOLD = 0.35

def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)

def validate_input(data: dict):
    required = ["amount", "rating", "delivery_time", "payment_method", "city_tier", "refund_requested"]
    for field in required:
        if field not in data:
            raise ValueError(f"Missing field: {field}")
    if not isinstance(data["amount"], (int, float)) or data["amount"] <= 0:
        raise ValueError("amount must be > 0")
    if not isinstance(data["rating"], (int, float)) or not (1 <= data["rating"] <= 5):
        raise ValueError("rating must be between 1 and 5")
    if not isinstance(data["delivery_time"], (int, float)) or data["delivery_time"] < 0:
        raise ValueError("delivery_time must be >= 0")
    if data["payment_method"] not in ["UPI", "Card", "COD", "Wallet"]:
        raise ValueError("Invalid payment_method")
    if data["city_tier"] not in ["Metro", "Tier-1", "Tier-2", "Tier-3"]:
        raise ValueError("Invalid city_tier")
    if data["refund_requested"] not in [0, 1]:
        raise ValueError("refund_requested must be 0 or 1")

def predict(data: dict, model=None):
    validate_input(data)
    if model is None:
        model = load_model()
    cols = list(model.feature_names_in_)
    row = {c: 0 for c in cols}
    if "order_value_inr" in row:
        row["order_value_inr"] = data["amount"]
    if "restaurant_rating" in row:
        row["restaurant_rating"] = data["rating"]
    if "actual_delivery_min" in row:
        row["actual_delivery_min"] = data["delivery_time"]
    if "promised_eta_min" in row:
        row["promised_eta_min"] = 45
    if "delay_min" in row:
        row["delay_min"] = max(0, data["delivery_time"] - 45)
    if "delay_ratio" in row:
        row["delay_ratio"] = max(0, data["delivery_time"] - 45) / 45
    pm_map = {"UPI": "payment_mode_UPI", "Card": "payment_mode_Card",
              "COD": "payment_mode_Cash on Delivery", "Wallet": "payment_mode_Wallet"}
    pm_col = pm_map.get(data["payment_method"])
    if pm_col in row:
        row[pm_col] = 1
    ct_col = f"city_tier_{data['city_tier']}"
    if ct_col in row:
        row[ct_col] = 1
    df = pd.DataFrame([row])[cols]
    proba = model.predict_proba(df)[0][1]
    decision = "FLAG" if proba >= THRESHOLD else "APPROVE"
    if proba >= 0.7:
        action = "Auto-reject refund / manual review"
    elif proba >= THRESHOLD:
        action = "Manual review"
    else:
        action = "Auto-approve refund"
    return {
        "refund_probability": round(float(proba), 4),
        "decision": decision,
        "policy_action": action,
        "threshold": THRESHOLD
    }

if __name__ == "__main__":
    sample = {
        "amount": 450, "rating": 2, "delivery_time": 75,
        "payment_method": "UPI", "city_tier": "Metro", "refund_requested": 1
    }
    print(predict(sample))