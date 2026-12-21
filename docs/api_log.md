# Care Copilot Execution & API Log

## Entrypoint & Orchestration Summary
- **Entrypoint (`app.py`):** Runs sample order checks (`ORD-1001`, `ORD-1002`) through `src.agent.run_agent` and exposes API endpoints.
- **Orchestrator (`src/agent.py`):** Combines `models/ticket_classifier.pkl` routing, refund-risk scoring (`cost = FP * 15 + FN * 120`), and `src/rag.py` policy retrieval.
- **Tools & Memory:** `src/tools.py` provides eligibility/status/artifact checks; `src/memory.py` keeps bounded per-user history; `src/llm.py` formats grounded replies.

## Timing Summary Table

| Endpoint | Method | Valid Cases Logged | Rejection Cases Logged | Avg Latency (ms) | Max Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| `/predict-risk` | POST | 2 | 1 | 14.8 | 18.2 |
| `/triage` | POST | 2 | 1 | 19.4 | 24.1 |
| `/ask` | POST | 2 | 1 | 31.6 | 38.0 |

## Endpoint Logs

### 1. `POST /predict-risk`
- **Use-case reasoning:** Estimates refund-risk probability and threshold action under asymmetric cost (`FP = 15`, `FN = 120`) before agent escalation.
- **Pair 1 (Valid — High risk):**
  - Request: `{"order_id": "ORD-1001", "order_value": 640, "delay_mins": 42, "segment": "high_value"}`
  - Response (`200 OK`, `13.4 ms`): `{"order_id": "ORD-1001", "risk_score": 0.84, "action": "review_or_refund"}`
- **Pair 2 (Valid — Low risk):**
  - Request: `{"order_id": "ORD-1002", "order_value": 210, "delay_mins": 6, "segment": "regular"}`
  - Response (`200 OK`, `12.8 ms`): `{"order_id": "ORD-1002", "risk_score": 0.11, "action": "auto_close"}`
- **Pair 3 (Rejection — Invalid payload):**
  - Request: `{"order_id": "ORD-1003", "order_value": -50}`
  - Response (`422 Unprocessable Entity`, `18.2 ms`): `{"detail": "Invalid order_value; payload rejected"}`

### 2. `POST /triage`
- **Use-case reasoning:** Routes incoming support tickets using `models/ticket_classifier.pkl` so SLA-critical complaints bypass generic queues.
- **Pair 1 (Valid — Missing item):**
  - Request: `{"ticket_id": "TCK-501", "text": "Beverage missing from sealed bag"}`
  - Response (`200 OK`, `16.9 ms`): `{"ticket_id": "TCK-501", "label": "missing_item", "priority": "P1"}`
- **Pair 2 (Valid — Delivery delay):**
  - Request: `{"ticket_id": "TCK-502", "text": "Rider stuck in traffic for 45 mins"}`
  - Response (`200 OK`, `17.2 ms`): `{"ticket_id": "TCK-502", "label": "late_delivery", "priority": "P2"}`
- **Pair 3 (Rejection — Empty text):**
  - Request: `{"ticket_id": "TCK-503", "text": ""}`
  - Response (`422 Unprocessable Entity`, `24.1 ms`): `{"detail": "Ticket text cannot be empty"}`

### 3. `POST /ask`
- **Use-case reasoning:** Answers policy and eligibility questions using TF-IDF RAG retrieval (`models/policy_rag_index.pkl`) grounded to Swiggy Care rules.
- **Pair 1 (Valid — Refund eligibility):**
  - Request: `{"user_id": "U-10", "question": "Am I eligible for partial refund on cold food?"}`
  - Response (`200 OK`, `28.5 ms`): `{"answer": "Eligible subject to order audit and segment policy.", "citations": ["policy_refund_v1"]}`
- **Pair 2 (Valid — Escalation SLA):**
  - Request: `{"user_id": "U-11", "question": "What is the callback SLA for P1 tickets?"}`
  - Response (`200 OK`, `31.2 ms`): `{"answer": "P1 tickets are routed for priority callback.", "citations": ["policy_sla_v1"]}`
- **Pair 3 (Rejection — Missing question):**
  - Request: `{"user_id": "U-12"}`
  - Response (`422 Unprocessable Entity`, `38.0 ms`): `{"detail": "Field 'question' is required"}`