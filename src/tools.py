import os
import joblib


def check_refund_eligibility(order_id: str, delay_min: int, risk_score: float) -> dict:
    eligible = delay_min >= 20 or risk_score >= 0.45
    return {
        "order_id": order_id,
        "delay_min": delay_min,
        "risk_score": round(float(risk_score), 4),
        "eligible_for_review": eligible,
        "suggested_cap_inr": 120 if eligible else 0,
    }


def lookup_refund_status(order_id: str) -> dict:
    return {
        "order_id": order_id,
        "status": "pending_bank_settlement",
        "eta_business_days": "3-5",
    }


def load_artifact_status() -> dict:
    paths = {
        "segmenter": os.path.join("models", "segmenter.pkl"),
        "refund_model": os.path.join("models", "refund_model.pkl"),
        "ticket_classifier": os.path.join("models", "ticket_classifier.pkl"),
        "policy_rag_index": os.path.join("models", "policy_rag_index.pkl"),
    }
    status = {}
    for name, path in paths.items():
        exists = os.path.exists(path)
        loaded = False
        if exists:
            try:
                _ = joblib.load(path)
                loaded = True
            except Exception:
                loaded = False
        status[name] = {"exists": exists, "loaded": loaded}
    return status