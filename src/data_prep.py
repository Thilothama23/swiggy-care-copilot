# Part A: Data cleaning + preparation
import pandas as pd
import os
RAW = "data/raw/orders.csv"
OUT = "data/processed/orders_clean.csv"
def main():
    df = pd.read_csv(RAW)
    print(f"Raw rows: {len(df)}")
    df = df.drop_duplicates()
    if "order_id" in df.columns:
        df = df.dropna(subset=["order_id"])
    if "city" in df.columns:
        df["city"] = df["city"].fillna("Unknown")
    if "status" in df.columns:
        df["status"] = df["status"].fillna("Unknown")
    if "amount" in df.columns:
        df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        df = df[df["amount"] >= 0]
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Clean rows: {len(df)}")
    print(f"Saved to {OUT}")
    print(df.head())
if __name__ == "__main__":
    main()