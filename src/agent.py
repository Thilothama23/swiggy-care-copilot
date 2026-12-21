import os
import joblib

from src.rag import retrieve_policy

TICKET_MODEL_PATH = os.path.join("models", "ticket_classifier.pkl")
REFUND_MODEL_PATH = os.path.join("models", "refund_model.pkl")
PROMPT_PATH = os.path.join("prompts", "system_prompt.md")


def load_system_prompt() -> str:
    if os.path.exists(PROMPT_PATH):
        with open(PROMPT_PATH, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    return "You are Swiggy Care Copilot. Route tickets accurately, ground answers in policy, and stay concise."


def classify_ticket(ticket_text: str) -> str:
    if os.path.exists(TICKET_MODEL_PATH):
        clf = joblib.load(TICKET_MODEL_PATH)
        return str(clf.predict([ticket_text])[0])
    return "general_support"


def estimate_refund_risk(order_context: dict | None) -> float:
    if not order_context:
        return 0.0
    if "refund_risk" in order_context:
        return float(order_context["refund_risk"])
    delay = float(order_context.get("delay_min", 0))
    return round(min(0.95, max(0.05, delay / 60.0)), 4)


def run_agent(ticket_text: str, order_context: dict | None = None, user_id: str = "demo_user") -> dict:
    _ = load_system_prompt()
    category = classify_ticket(ticket_text)
    risk_score = estimate_refund_risk(order_context)
    policies = retrieve_policy(f"{category}: {ticket_text}", top_k=2)

    memory_note = None
    try:
        from src.memory import MemoryStore  # type: ignore

        mem = MemoryStore()
        mem.add(user_id, ticket_text)
        memory_note = "recorded"
    except Exception:
        memory_note = "skipped"

    action = "escalate_refund_review" if (category in {"refund_status", "wrong_or_missing_item", "late_delivery"} and risk_score >= 0.4) else "standard_care_reply"
    top_policy = policies[0]["text"] if policies else "Follow standard care policy."

    response = (
        f"[{category} | risk={risk_score:.2f} | action={action}] "
        f"Policy check: {top_policy}"
    )
    return {
        "user_id": user_id,
        "category": category,
        "risk_score": risk_score,
        "action": action,
        "policies": policies,
        "memory": memory_note,
        "response": response,
    }


if __name__ == "__main__":
    sample_cases = [
        ("my refund is pending for 4 days", {"delay_min": 25}),
        ("app otp not coming on login", {"delay_min": 0}),
    ]
    for text, ctx in sample_cases:
        out = run_agent(text, ctx)
        print(out["response"])