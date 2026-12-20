# Part A: Feature engineering
import pandas as pd
import os
INP = "data/processed/orders_clean.csv"
OUT = "data/processed/features.csv"
def main():
    df = pd.read_csv(INP)
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y", errors="coerce")
    df["is_weekend"] = df["order_date"].dt.dayofweek.isin([5,6]).astype(int)
    df["is_night_order"] = df["order_hour"].apply(lambda x: 1 if x >= 22 or x <= 5 else 0) if "order_hour" in df.columns else 0
    if "avg_order_value_inr" in df.columns:
        df["is_high_value"] = (df["avg_order_value_inr"] > 500).astype(int)
    if "orders_last_90d" in df.columns:
        df["is_frequent"] = (df["orders_last_90d"] >= 10).astype(int)
    if "customer_tenure_days" in df.columns:
        df["is_new_customer"] = (df["customer_tenure_days"] < 90).astype(int)
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Features saved: {len(df)} rows, {len(df.columns)} cols")
    print(df[["is_weekend","is_night_order"]].head())
if __name__ == "__main__":
    main()