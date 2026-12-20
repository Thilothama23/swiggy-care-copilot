from src.data import load_orders, load_tickets

def search_orders(query: str, limit: int = 5):
    df = load_orders()
    query = query.lower().strip()
    if not query:
        return []
    mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False))
    matched = df[mask.any(axis=1)]
    return matched.head(limit).to_dict(orient="records")

def search_tickets(query: str, limit: int = 5):
    df = load_tickets()
    query = query.lower().strip()
    if not query:
        return []
    mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False))
    matched = df[mask.any(axis=1)]
    return matched.head(limit).to_dict(orient="records")

def get_context(order_id=None, ticket_id=None):
    ctx = {}
    if order_id:
        df = load_orders()
        row = df[df["order_id"] == order_id]
        if not row.empty:
            ctx["order"] = row.iloc[0].to_dict()
    if ticket_id:
        df = load_tickets()
        row = df[df["ticket_id"] == ticket_id]
        if not row.empty:
            ctx["ticket"] = row.iloc[0].to_dict()
    return ctx