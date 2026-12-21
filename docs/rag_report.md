# Policy RAG Report (Part D)

## 1. Index & Chunking
- **Retriever:** TF-IDF (`ngram_range=(1, 2)`, `stop_words="english"`) + cosine similarity.
- **Artifact:** `models/policy_rag_index.pkl` (indexes policy chunks from `data/policies/` or `docs/policies/`, with fallback policy snippets).

## 2. Retrieval Verification
- Verified via `python -m src.rag` (indexed 5 policy chunks and returned top-k matches with cosine similarity scores).