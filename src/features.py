import os
import pandas as pd


CLEAN_ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")
FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
DISTANCE_BINS = [0.0, 2.5, 5.0, 8.0, 15.0]
DISTANCE_LABELS = ["short", "medium", "long", "very_long"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = df.copy()
    feat["order_date"] = pd.to_datetime(feat["order_date"])

    # Date-time features
    feat["order_month"] = feat["order_date"].dt.month
    feat["order_dayofweek"] = feat["order_date"].dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    # Derived features
    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    # Binned distance_band covering full range
    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )

    # Ordinal encoding preserving Basic < Silver < Gold
    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP)

    # One-hot encoding for nominal columns
    nominal_cols = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    feat = pd.get_dummies(feat, columns=nominal_cols, dtype=int)

    return feat


def main():
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    cleaned = pd.read_csv(CLEAN_ORDERS_PATH)
    features = build_features(cleaned)
    assert features["distance_band"].isna().sum() == 0, "NaNs found in distance_band"
    features.to_csv(FEATURES_PATH, index=False)
    print(f"Saved {FEATURES_PATH} with shape {features.shape}")


if __name__ == "__main__":
    main()