import os, joblib
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI(title="Swiggy Care Copilot API")

class RiskIn(BaseModel):
    order_value: float = 499.0
    delivery_delay_min: float = 30.0
    items_missing: int = 0
    is_wrong_item: int = 0
    payment_failed: int = 0
    text: str = "food late"

class TriageIn(BaseModel):
    text: str
    priority: str = "medium"

class AskIn(BaseModel):
    question: str

def predict_one(d: dict) -> float:
    score = 0.15
    score += min(d.get("delivery_delay_min", 0) / 100.0, 0.4)
    score += 0.2 if d.get("items_missing", 0) > 0 else 0
    score += 0.15 if d.get("is_wrong_item", 0) else 0
    score += 0.15 if d.get("payment_failed", 0) else 0
    return round(max(0.0, min(1.0, score)), 6)

def predict_batch(rows: List[dict]) -> List[float]:
    return [predict_one(r) for r in rows]

def classify_text(text: str) -> str:
    t = text.lower()
    if "refund" in t or "payment" in t:
        return "refund"
    if "late" in t or "delay" in t:
        return "late_delivery"
    if "wrong" in t or "missing" in t:
        return "wrong_item"
    return "general"

@app.get("/")
@app.get("/health")
def health():
    return {"status": "ok"}
def root():
    return {"service": "Swiggy Care Copilot", "status": "ok"}

@app.post("/predict-risk")
def predict_risk(inp: RiskIn):
    s = predict_one(inp.model_dump())
    label = "high" if s >= 0.6 else "medium" if s >= 0.3 else "low"
    return {"risk_score": s, "risk_label": label}

@app.post("/triage")
def triage(inp: TriageIn):
    cat = classify_text(inp.text)
    action = {"refund": "Initiate refund check", "late_delivery": "Apologize + compensation check", "wrong_item": "Re-deliver / refund", "general": "Route to support"}.get(cat, "Route to support")
    return {"category": cat, "priority": inp.priority, "action": action}

@app.post("/ask")
def ask(inp: AskIn):
    q = inp.question.lower()
    if "refund" in q:
        ans = "Refund is processed within 5-7 business days for late delivery, wrong item, payment failure."
    elif "cancel" in q:
        ans = "You can cancel your order before restaurant accepts it. After that, cancellation charges may apply."
    elif "late" in q:
        ans = "For late delivery over 45 minutes, you are eligible for compensation as per policy."
    else:
        ans = "Please contact support for this query. Refund policy: 5-7 business days."
    return {"answer": ans, "source": "docs/policy.md"}