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