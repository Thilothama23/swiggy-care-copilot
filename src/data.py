import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "raw"

def read_orders(path=None):
    if path is None:
        path = DATA / "orders.csv"
    return pd.read_csv(path)

def read_tickets(path=None):
    if path is None:
        path = DATA / "tickets.csv"
    return pd.read_csv(path)

# Pazhaya functions - vera edathula use aagalam, apdiye vechom
def load_orders():
    return read_orders()

def load_tickets():
    return read_tickets()

def load_policy():
    return (DATA / "policies.md").read_text(encoding="utf-8")

def get_order(order_id):
    df = load_orders()
    row = df[df["order_id"] == order_id]
    if row.empty:
        return None
    return row.iloc[0].to_dict()

def get_ticket(ticket_id):
    df = load_tickets()
    row = df[df["ticket_id"] == ticket_id]
    if row.empty:
        return None
    return row.iloc[0].to_dict()

def audit_orders(df):
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(include="all"),
    }

def clean_orders(df):
    df = df.copy()
    # 1. Duplicates remove
    df = df.drop_duplicates(keep="first")
    # 2. order_date -> datetime, explicit format DD-MM-YYYY
    df["order_date"] = pd.to_datetime(df["order_date"], format="%d-%m-%Y")
    # 3. Missing fill - median, outlier la paathikathu
    df["restaurant_rating"] = df["restaurant_rating"].fillna(df["restaurant_rating"].median())
    df["customer_age"] = df["customer_age"].fillna(df["customer_age"].median())
    # 4. is_high_value_order - IQR rule, delete panna koodathu
    q1 = df["order_value_inr"].quantile(0.25)
    q3 = df["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df["is_high_value_order"] = (df["order_value_inr"] < lower) | (df["order_value_inr"] > upper)
    return df