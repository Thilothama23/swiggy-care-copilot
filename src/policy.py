from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
POLICY_FILE = BASE / "data" / "raw" / "policies.md"

def load_policy_text():
    return POLICY_FILE.read_text(encoding="utf-8")

def get_policy():
    text = load_policy_text()
    return {"raw_text": text}

def is_refund_allowed(reason: str):
    text = load_policy_text().lower()
    reason = reason.lower()
    if "missing" in reason or "wrong item" in reason or "damaged" in reason:
        return True
    if "late" in reason:
        return "late" in text
    return False