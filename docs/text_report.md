# Text Classification Report (Part C)

## 1. Preprocessing & Split
- **Dataset:** `data/raw/tickets.csv` (stratified `80/20` train/test split, `random_state=42`, test support = `180` across 6 categories).
- **Cleaning:** Lowercasing, whitespace tokenization, and stripping URLs (`http://`, `https://`), `@mentions`, and `#hashtags`.

## 2. Model Comparison
- **TF-IDF configuration:** Word + bigram features (`ngram_range=(1, 2)`, `max_features=3000`).
- **TFIDF+LogReg:** Macro F1 = `0.9555` (accuracy = `0.9556`).
- **TFIDF+LinearSVC (Champion):** Macro F1 = `0.9832` (saved to `models/ticket_classifier.pkl`).

## 3. Error Analysis & Routing Takeaway
- LinearSVC cleanly separates `food_quality`, `late_delivery`, `payment_failure`, `refund_status`, `wrong_or_missing_item`, and `app_or_account` with minimal confusion.
- Remaining edge cases sit around overlapping phrasing between `app_or_account`, `refund_status`, and `wrong_or_missing_item`, so downstream routing still pairs classifier confidence with order/refund risk signals.