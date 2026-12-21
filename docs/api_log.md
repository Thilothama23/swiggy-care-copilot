# Care Copilot Execution & API Log

- **Entrypoint (`app.py`):** Runs sample order checks (`ORD-1001`, `ORD-1002`) through `src.agent.run_agent`.
- **Orchestrator (`src/agent.py`):** Combines `models/ticket_classifier.pkl` routing, refund-risk scoring (`cost = FP * 15 + FN * 120`), and `src/rag.py` policy retrieval.
- **Tools & Memory:** `src/tools.py` provides eligibility/status/artifact checks; `src/memory.py` keeps bounded per-user history; `src/llm.py` formats grounded replies.