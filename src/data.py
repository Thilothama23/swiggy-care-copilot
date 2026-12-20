import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "raw"

def load_orders():
    return pd.read_csv(DATA / "orders.csv")

def load_tickets():
    return pd.read_csv(DATA / "tickets.csv")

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