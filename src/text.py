# Part C: Ticket text classification - TF-IDF + Logistic Regression
import pandas as pd, joblib, os, glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
def main():
    files = glob.glob("data/raw/*ticket*.csv") + glob.glob("data/raw/*.csv")
    print("Files:", files)
    df = None
    for f in files:
        t = pd.read_csv(f)
        if any(c in t.columns for c in ["ticket_text","text","message","issue","description"]):
            df = t; print("Using:", f); break
    if df is None:
        print("No ticket file found"); return
    text_col = next(c for c in ["ticket_text","text","message","issue","description"] if c in df.columns)
    label_col = next((c for c in ["category","issue_type","label","ticket_category"] if c in df.columns), None)
    if label_col is None:
        print("No label col, cols:", list(df.columns)); return
    df = df.dropna(subset=[text_col, label_col])
    X_train, X_test, y_train, y_test = train_test_split(df[text_col].astype(str), df[label_col], test_size=0.2, random_state=42)
    vec = TfidfVectorizer(max_features=2000, stop_words="english")
    Xtr = vec.fit_transform(X_train); Xte = vec.transform(X_test)
    m = LogisticRegression(max_iter=1000)
    m.fit(Xtr, y_train)
    print("Accuracy:", accuracy_score(y_test, m.predict(Xte)))
    print(classification_report(y_test, m.predict(Xte)))
    os.makedirs("models", exist_ok=True)
    joblib.dump((vec, m), "models/ticket_classifier.pkl")
    print("Saved to models/ticket_classifier.pkl")
if __name__ == "__main__":
    main()