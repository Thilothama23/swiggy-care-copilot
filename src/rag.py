# Part D: Policy RAG - TF-IDF retrieval + grounded answers
import os, glob, joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
POLICY_DIR = "docs"
OUT = "data/processed/rag_answers.csv"
QUESTIONS = [
    "What is the refund policy for late delivery?",
    "How long does a refund take?",
    "What is the policy for wrong or missing item?",
    "What is the policy for payment failure?",
    "Can I cancel my order?",
    "What is the policy for damaged food?",
    "How to escalate a complaint?",
    "What is the compensation for late delivery?",
    "What is the refund policy for cancelled order by restaurant?",
    "Is there a refund for cold food?",
    "What documents are needed for refund?",
    "What is the policy for duplicate charges?",
]
def load_docs():
    docs = []
    for f in glob.glob(os.path.join(POLICY_DIR, "*.md")) + glob.glob(os.path.join(POLICY_DIR, "*.txt")):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            docs.append((os.path.basename(f), fh.read()))
    if not docs:
        docs = [("policy.md", "Refund is processed within 5-7 business days for late delivery, wrong item, payment failure. Contact support to escalate.")]
    return docs
def main():
    docs = load_docs()
    texts = [d[1] for d in docs]
    vec = TfidfVectorizer(stop_words="english").fit(texts)
    doc_vecs = vec.transform(texts)
    rows = []
    for q in QUESTIONS:
        qv = vec.transform([q])
        sims = cosine_similarity(qv, doc_vecs)[0]
        best = int(sims.argmax())
        src, text = docs[best]
        # grounded snippet - first 500 chars around best match
        snippet = text[:600].replace("\n", " ")
        rows.append({"question": q, "answer": snippet, "source": src, "score": float(sims[best])})
        print(f"Q: {q}\nA: {snippet[:200]}...\nSource: {src} Score: {sims[best]:.2f}\n")
    os.makedirs("data/processed", exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("Saved to", OUT)
if __name__ == "__main__":
    main()