import pandas as pd

def build_features(df):
    df = df.copy()
    # order_date datetime aakku
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    # Date-time features
    df["order_month"] = df["order_date"].dt.month
    df["order_dayofweek"] = df["order_date"].dt.dayofweek
    df["is_weekend"] = df["order_dayofweek"].isin([5, 6]).astype(int)

    # Derived features
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]

    # distance_band - manual bins, full range cover
    # Edges: 0-2, 2-4, 4-6, 6-9, 9-14
    bins = [0, 2, 4, 6, 9, 20]
    labels = ["0-2km", "2-4km", "4-6km", "6-9km", "9+km"]
    df["distance_band"] = pd.cut(df["delivery_distance_km"], bins=bins, labels=labels, include_lowest=True)

    # membership_level_code - Basic < Silver < Gold
    mapping = {"Basic": 0, "Silver": 1, "Gold": 2}
    df["membership_level_code"] = df["membership_level"].map(mapping)

    # One-hot for nominal columns
    df = pd.get_dummies(df, columns=["city_tier", "cuisine_category", "payment_mode", "weather"], dtype=int)

    return df

if __name__ == "__main__":
    import os
    df = pd.read_csv("data/processed/orders_clean.csv")
    out = build_features(df)
    os.makedirs("data/processed", exist_ok=True)
    out.to_csv("data/processed/orders_features.csv", index=False)
    print(f"Features saved: {len(out)} rows, {len(out.columns)} cols")