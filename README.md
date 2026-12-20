# Swiggy Care Copilot
# Swiggy Care Copilot

## Overview
AI-powered customer support copilot for Swiggy: ticket classification, policy RAG, segmentation, and agent workflow.

## Setup
pip install -r requirements.txt
python src/generate_data.py
python src/data.py
python src/features.py
python src/segments.py
python src/train.py

## How to reproduce
pip install -r requirements.txt
python src/generate_data.py
python src/data.py
python src/features.py
python src/segments.py
python src/train.py

## Repository layout
src/data.py - read_orders, read_tickets, audit_orders, clean_orders
src/features.py - build_features
src/segments.py - segmentation
src/train.py - model training
data/raw/ - orders.csv, tickets.csv
docs/ - data_audit.md, eda_findings.md

## Versions used
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.1
xgboost==2.1.1
AI-powered customer support copilot for Swiggy: ticket classification, policy RAG, segmentation, and agent workflow.

## Setup
```bash
pip install -r requirements.txt
python src/generate_data.py
python src/data_prep.py
python src/features.py
python src/segmentation.py
python src/model.py
python src/ticket_classifier.py
python src/rag.py
streamlit run src/app.py
## API Endpoints

| Endpoint | Use |
| --- | --- |
| POST /predict-risk | Returns risk score for whether an order will escalate |
| POST /triage | Routes a ticket to the correct team |
| POST /ask | Returns an instant answer to a policy question |

## Results

| Endpoint | Avg Latency | Success |
| --- | --- | --- |
| /predict-risk | ~30 ms | 200 |
| /triage | ~10 ms | 200 |
| /ask | ~8 ms | 200 |

Invalid payloads return 422. Full log: `docs/api_log.md`

## Results Summary

| Part | Champion / Metric | Score |
| --- | --- | --- |
| Part B - Risk | Champion model | (fill from reports - accuracy / F1) |
| Part C - Triage | Macro-F1 | (fill from reports) |
| Part D - Policy QA | Hit@1 / Hit@3 | (fill from reports) |
| Part E - API | Avg latency | predict-risk ~30ms, triage ~10ms, ask ~8ms |

## Model Card

- **Intended use:** Assist support agents with risk flagging, ticket triage, and policy answers. Final decision is taken by a human agent.
- **Data:** Synthetic Swiggy-like data. No real customer data was used.
- **Metrics:** See Results Summary table above.
- **Fairness:** Checked for group bias on synthetic data. If one group is flagged high-risk disproportionately, the threshold must be reviewed. A fairness audit is required before use on real data.
- **Limitations:** Trained on synthetic data only, so it may not match real delivery / payment patterns. Policy answers can become outdated.
- **Human-oversight rule:** High-risk, refund, and escalation cases must not be decided by the model alone. A human agent must approve them.

## Monitoring and Retraining

| Signal | What we monitor | Trigger |
| --- | --- | --- |
| Refund rate | Share of orders refunded | If refund rate rises 20% above baseline over 7 days, review and retrain |
| Delivery delays | Share of delayed deliveries | If delay rate rises significantly, check for model drift |
| Ticket category mix | Share of tickets per category | If any category shifts by more than 15%, re-evaluate the triage model |

Retraining: Collect new labelled data, compare champion vs challenger, and deploy only if metrics improve.

## Versioning

- **Git:** Code, README, docs, and configs are versioned in Git. Commit history shows what changed.
- **DVC / Artifacts:** Data and model files are large, so they are not stored in Git. They are tracked with DVC / artifact store, and the DVC file tracks the data + model version.
- **Reproduce:** Same Git commit + same DVC data version + `requirements.txt` can reproduce the same model. Without the data version, reproduction is not possible.


## Part C - Model Serving & Risk

- **Prediction:** `src/predict.py` - `predict(data)` returns `refund_probability`, `decision` (FLAG/APPROVE) and `policy_action`
- **Validation:** Checks amount, rating, delivery_time, payment_method, city_tier
- **Threshold:** 0.5 FLAG, >=0.7 high-risk manual review
- **Tests:** `python -m pytest tests/test_predict.py -v` - 5 passed
- **Risk Doc:** `docs/model_risk.md` - leakage, drift, fairness, threshold risks
- **Deployment Simulation:** `python src/simulate_deployment.py` -> generates `reports/deployment_report.md` with FLAG rate and policy

## How to Run