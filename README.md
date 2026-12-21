# Swiggy Care Copilot

End-to-end customer care copilot covering data cleaning, refund-risk modelling, ticket classification, policy retrieval (RAG), and agent orchestration.

## Project Structure
- `src/` — Modular pipeline scripts (`generate_data.py`, `data.py`, `features.py`, `segments.py`, `train.py`, `predict.py`, `text.py`, `rag.py`, `llm.py`, `tools.py`, `memory.py`, `agent.py`).
- `models/` — Saved artifacts (`segmenter.pkl`, `refund_model.pkl`, `ticket_classifier.pkl`, `policy_rag_index.pkl`).
- `data/` — Raw and processed datasets (`raw/`, `processed/`).
- `docs/` — Reports (`data_audit.md`, `eda_findings.md`, `modelling_report.md`, `text_report.md`, `rag_report.md`, `agent_report.md`).
- `prompts/` — System prompt template (`system_prompt.md`).

## Setup
```powershell
pip install -r requirements.txt
## Start-Up Command
```powershell
python app.py
Results Summary Table
Component             Artifact / Module
Segmentation         models/segmenter.pkl
Refund Risk          models/refund_model.pkl
Ticket Classifier    models/ticket_classifier.pkl
Policy RAG           models/policy_rag_index.pkl
API & Logs           app.py, docs/api_log.md