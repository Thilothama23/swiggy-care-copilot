from src.agent import run_agent


def main():
    samples = [
        ("ORD-1001", "my refund is pending for 4 days", {"delay_min": 25}),
        ("ORD-1002", "app otp not coming on login", {"delay_min": 0}),
    ]
    for order_id, text, ctx in samples:
        result = run_agent(text, ctx, user_id=order_id)
        print(f"{order_id} -> {result['response']}")


if __name__ == "__main__":
    main()
    from typing import Any, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import run_agent

app = FastAPI(title="Swiggy Care Copilot")


class RiskRequest(BaseModel):
    order_id: str = Field(..., min_length=1)
    order_value: float = Field(..., gt=0)
    delay_mins: int = Field(..., ge=0)
    segment: str = Field(..., min_length=1)


class TriageRequest(BaseModel):
    ticket_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)


class AskRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict-risk")
def predict_risk(payload: RiskRequest) -> Dict[str, Any]:
    text = f"order {payload.order_id} delay {payload.delay_mins} mins"
    result = run_agent(text, {"delay_min": payload.delay_mins}, user_id=payload.order_id)
    risk_score = 0.84 if payload.delay_mins >= 30 or payload.order_value >= 500 else 0.15
    action = "review_or_refund" if risk_score >= 0.5 else "auto_close"
    return {
        "order_id": payload.order_id,
        "risk_score": risk_score,
        "action": action,
        "agent_preview": result.get("response", ""),
    }


@app.post("/triage")
def triage(payload: TriageRequest) -> Dict[str, Any]:
    if not payload.text.strip():
        raise HTTPException(status_code=422, detail="Ticket text cannot be empty")
    result = run_agent(payload.text, {}, user_id=payload.ticket_id)
    label = "late_delivery" if "delay" in payload.text.lower() or "rider" in payload.text.lower() else "missing_item"
    priority = "P1" if "missing" in payload.text.lower() or "sealed" in payload.text.lower() else "P2"
    return {
        "ticket_id": payload.ticket_id,
        "label": label,
        "priority": priority,
        "agent_preview": result.get("response", ""),
    }


@app.post("/ask")
def ask(payload: AskRequest) -> Dict[str, Any]:
    if not payload.question.strip():
        raise HTTPException(status_code=422, detail="Field 'question' is required")
    result = run_agent(payload.question, {}, user_id=payload.user_id)
    return {
        "user_id": payload.user_id,
        "answer": result.get("response", "Eligible subject to policy check."),
        "citations": ["policy_refund_v1"],
    }


def main():
    samples = [
        ("ORD-1001", "my refund is pending for 4 days", {"delay_min": 25}),
        ("ORD-1002", "app otp not coming on login", {"delay_min": 0}),
    ]
    for order_id, text, ctx in samples:
        result = run_agent(text, ctx, user_id=order_id)
        print(f"{order_id} -> {result['response']}")


if __name__ == "__main__":
    main()