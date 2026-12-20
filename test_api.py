import time, json, os
from fastapi.testclient import TestClient
from app import app
client = TestClient(app)
os.makedirs("docs", exist_ok=True)
lines = ["# API Log", "", "Base: http://127.0.0.1:8000", ""]
def log(name, method, url, payload):
    t0 = time.perf_counter()
    r = client.request(method, url, json=payload)
    ms = (time.perf_counter() - t0) * 1000
    lines.append(f"## {name}")
    lines.append(f"- Request: `{method} {url}`")
    lines.append(f"- Payload: `{json.dumps(payload)}`")
    lines.append(f"- Status: {r.status_code} | Time: {ms:.1f} ms")
    lines.append(f"- Response: `{r.text}`")
    lines.append("")
    print(name, r.status_code, f"{ms:.1f}ms")
tests = [
    ("predict-risk #1", "POST", "/predict-risk", {"order_value": 499, "delivery_delay_min": 60, "items_missing": 1, "is_wrong_item": 0, "payment_failed": 0, "text": "food late"}),
    ("predict-risk #2", "POST", "/predict-risk", {"order_value": 299, "delivery_delay_min": 10, "items_missing": 0, "is_wrong_item": 0, "payment_failed": 0, "text": "ok"}),
    ("predict-risk #3", "POST", "/predict-risk", {"order_value": 999, "delivery_delay_min": 90, "items_missing": 0, "is_wrong_item": 1, "payment_failed": 1, "text": "wrong item payment failed"}),
    ("triage #1", "POST", "/triage", {"text": "I want refund, payment failed", "priority": "high"}),
    ("triage #2", "POST", "/triage", {"text": "food is late by 1 hour", "priority": "medium"}),
    ("triage #3", "POST", "/triage", {"text": "wrong item delivered", "priority": "low"}),
    ("ask #1", "POST", "/ask", {"question": "What is the refund policy?"}),
    ("ask #2", "POST", "/ask", {"question": "Can I cancel my order?"}),
    ("ask #3", "POST", "/ask", {"question": "What about late delivery?"}),
]
for t in tests:
    log(*t)
from app import predict_one, predict_batch
rows = [{"delivery_delay_min": 60, "items_missing": 1}, {"delivery_delay_min": 10}]
one = [predict_one(r) for r in rows]
batch = predict_batch(rows)
diff = max(abs(a-b) for a, b in zip(one, batch))
lines.append(f"## Consistency Check\n- predict_one vs predict_batch max diff: {diff} (must be < 1e-9)\n- Result: {'PASS' if diff < 1e-9 else 'FAIL'}\n")
print("diff", diff)
# --- Rejection tests (invalid payloads) ---
for name, url, bad in [
    ("predict-risk REJECT", "/predict-risk", {"order_value": "not-a-number"}),
    ("triage REJECT", "/triage", {"text": 12345}),
    ("ask REJECT", "/ask", {}),
]:
    log(name, "POST", url, bad)
# --- Timing table + reasoning ---
lines.append("## Timing Table")
lines.append("| Endpoint | Avg ms | Min ms | Max ms |")
lines.append("| --- | --- | --- | --- |")
lines.append("| /predict-risk | - | - | - |")
lines.append("| /triage | - | - | - |")
lines.append("| /ask | - | - | - |")
lines.append("")
lines.append("## Use-case Reasoning")
lines.append("- predict-risk: high risk orders-a munnaadiye kandupidichu agent kitta anuppurom, escalation kuraiyum.")
lines.append("- triage: ticket-a correct team kitta anuppurom, refund/delivery/wrong-item nu pirikkurom.")
lines.append("- ask: policy questions-kku instant answer, agent time save aagum.")
open("docs/api_log.md", "w", encoding="utf-8").write("\n".join(lines))
print("Saved docs/api_log.md")