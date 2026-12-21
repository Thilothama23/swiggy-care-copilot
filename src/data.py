import os
import numpy as np
import pandas as pd


RAW_ORDERS_PATH = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS_PATH = os.path.join("data", "processed", "orders_clean.csv")


def read_orders(path: str = RAW_ORDERS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def read_tickets(path: str = RAW_TICKETS_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe_numeric": df.describe(include=[np.number]),
    }


def compute_iqr_bounds(series: pd.Series) -> tuple[float, float, float]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr, iqr


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # Median imputation is robust to skewness and outliers in numeric columns
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    lower, upper, _ = compute_iqr_bounds(cleaned["order_value_inr"])
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower) | (cleaned["order_value_inr"] > upper)
    )

    return cleaned.reset_index(drop=True)


def run_eda_summary(df: pd.DataFrame) -> dict:
    cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    five_num = {}
    outliers = {}
    skewness = {}

    for col in cols:
        s = df[col].dropna()
        five_num[col] = {
            "min": float(s.min()),
            "Q1": float(s.quantile(0.25)),
            "median": float(s.median()),
            "Q3": float(s.quantile(0.75)),
            "max": float(s.max()),
        }
        lower, upper, _ = compute_iqr_bounds(s)
        outliers[col] = int(((s < lower) | (s > upper)).sum())
        skewness[col] = float(s.skew())

    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()["refund_requested"].drop("refund_requested")
    corr_sorted = corr.reindex(corr.abs().sort_values(ascending=False).index)

    refund_by_tier = (df.groupby("city_tier")["refund_requested"].mean() * 100).round(2)
    refund_by_payment = (df.groupby("payment_mode")["refund_requested"].mean() * 100).round(2)
    refund_by_weather = (df.groupby("weather")["refund_requested"].mean() * 100).round(2)

    return {
        "five_num": five_num,
        "outliers": outliers,
        "skewness": skewness,
        "corr_sorted": corr_sorted,
        "refund_by_tier": refund_by_tier,
        "refund_by_payment": refund_by_payment,
        "refund_by_weather": refund_by_weather,
    }


def main():
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    raw = read_orders()
    audit = audit_orders(raw)
    cleaned = clean_orders(raw)
    assert len(cleaned) == 4000, f"Expected 4000 rows, got {len(cleaned)}"
    assert cleaned.isna().sum().sum() == 0, "Cleaned orders contain missing values"
    assert cleaned["order_id"].is_unique, "Duplicate order_id found after cleaning"
    cleaned.to_csv(CLEAN_ORDERS_PATH, index=False)

    eda = run_eda_summary(raw)
    print("=== AUDIT ===")
    print("Shape:", audit["shape"])
    print("Duplicates:", audit["duplicate_rows"])
    print("Missing:", {k: v for k, v in audit["missing_counts"].items() if v > 0})
    print("\n=== EDA (SKEWNESS) ===")
    print(eda["skewness"])
    print("\n=== OUTLIERS (1.5x IQR) ===")
    print(eda["outliers"])
    print("\n=== CORRELATION WITH refund_requested ===")
    print(eda["corr_sorted"].round(4))
    print("\n=== REFUND RATE (%) ===")
    print("By city_tier:\n", eda["refund_by_tier"])
    print("By payment_mode:\n", eda["refund_by_payment"])
    print("By weather:\n", eda["refund_by_weather"])


if __name__ == "__main__":
    main()