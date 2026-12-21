import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

TICKETS_PATH = os.path.join("data", "raw", "tickets.csv")
TEXT_MODEL_PATH = os.path.join("models", "ticket_classifier.pkl")


def clean_ticket_text(text: str) -> str:
    tokens = []
    for tok in str(text).lower().split():
        if tok.startswith(("http://", "https://", "@", "#")):
            continue
        tokens.append(tok)
    return " ".join(tokens)


def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(TICKETS_PATH)
    df["clean_text"] = df["ticket_text"].apply(clean_ticket_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["category"], test_size=0.20, stratify=df["category"], random_state=42
    )

    lr_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    svc_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
        ("clf", LinearSVC(random_state=42)),
    ])

    for name, pipe in [("TFIDF+LogReg", lr_pipe), ("TFIDF+LinearSVC", svc_pipe)]:
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        f1 = f1_score(y_test, preds, average="macro")
        print(f"\n=== {name} | Macro F1={f1:.4f} ===")
        print(confusion_matrix(y_test, preds))
        print(classification_report(y_test, preds, digits=4))

    lr_pipe.fit(X_train, y_train)
    svc_pipe.fit(X_train, y_train)
    best_pipe = svc_pipe if f1_score(y_test, svc_pipe.predict(X_test), average="macro") >= f1_score(
        y_test, lr_pipe.predict(X_test), average="macro"
    ) else lr_pipe

    joblib.dump(best_pipe, TEXT_MODEL_PATH)
    print(f"\nSaved ticket routing model to {TEXT_MODEL_PATH}")


if __name__ == "__main__":
    main()