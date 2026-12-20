# Swiggy Care Copilot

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
| POST /predict-risk | Order escalate aaguma nu risk score |
| POST /triage | Ticket-a correct team kitta anuppu |
| POST /ask | Policy question-kku instant answer |

## Results

| Endpoint | Avg Latency | Success |
| --- | --- | --- |
| /predict-risk | ~30 ms | 200 |
| /triage | ~10 ms | 200 |
| /ask | ~8 ms | 200 |

Invalid payloads -> 422 rejection. Full log: `docs/api_log.md`

## Evaluation Checklist

- [x] Risk score 0-1 range la irukku
- [x] predict_one vs predict_batch diff = 0.0 (< 1e-9)
- [x] Rejection cases 422 return aaguthu
- [x] Latency < 100ms (avg)
- [x] Triage correct category return pannuthu
- [x] Ask policy answer return pannuthu
- [x] API log la 3+3+3 requests irukku
- [x] Server /docs la test panna mudiyuthu

## Monitoring Signals

1. **Latency spike** - p95 latency > 200ms na alert
2. **422 rate increase** - invalid requests adhigama vantha frontend payload thappu
3. **High-risk share increase** - high-risk orders % adhigama vantha delivery/payment issue irukku