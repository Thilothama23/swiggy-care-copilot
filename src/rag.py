import glob
import os
import re
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

INDEX_PATH = os.path.join("models", "policy_rag_index.pkl")

DEFAULT_POLICIES = [
    (
        "refund_delay",
        "Orders delayed well past promised ETA or delivered during heavy rain may qualify for partial or full refund after verification.",
    ),
    (
        "missing_items",
        "Missing or wrong items require item-level check or photo evidence before issuing refund credits.",
    ),
    (
        "payment_failure",
        "Failed or double-charged payments usually auto-reconcile in 3-5 business days; escalate only if unsettled.",
    ),
    (
        "refund_status",
        "Approved refunds reflect in source account or wallet depending on payment mode; check ARN/reference ID first.",
    ),
    (
        "account_access",
        "App login, OTP, and account issues route to support specialist without triggering refund workflows.",
    ),
]


def load_policy_chunks() -> list[dict]:
    chunks = []
    patterns = [
        os.path.join("data", "policies", "*.md"),
        os.path.join("data", "policies", "*.txt"),
        os.path.join("docs", "policies", "*.md"),
    ]
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
            parts = [p.strip() for p in re.split(r"\n\s*\n+", text) if len(p.strip()) > 20]
            for i, part in enumerate(parts):
                chunks.append({"source": os.path.basename(path), "chunk_id": i, "text": part})

    if not chunks:
        for idx, (source, text) in enumerate(DEFAULT_POLICIES):
            chunks.append({"source": f"{source}.md", "chunk_id": idx, "text": text})
    return chunks


def build_index() -> dict:
    os.makedirs("models", exist_ok=True)
    chunks = load_policy_chunks()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform([c["text"] for c in chunks])
    bundle = {"chunks": chunks, "vectorizer": vectorizer, "matrix": matrix}
    joblib.dump(bundle, INDEX_PATH)
    return bundle


def retrieve_policy(query: str, top_k: int = 3, bundle: dict | None = None) -> list[dict]:
    if bundle is None:
        bundle = joblib.load(INDEX_PATH) if os.path.exists(INDEX_PATH) else build_index()
    q_vec = bundle["vectorizer"].transform([query])
    scores = cosine_similarity(q_vec, bundle["matrix"]).ravel()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [
        {**bundle["chunks"][int(i)], "score": round(float(scores[int(i)]), 4)}
        for i in top_idx
    ]


if __name__ == "__main__":
    bundle = build_index()
    print(f"Indexed {len(bundle['chunks'])} policy chunks -> {INDEX_PATH}")
    for hit in retrieve_policy("order delayed in rain refund eligibility", top_k=2):
        print(hit)