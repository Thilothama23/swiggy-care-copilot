# Model Risk Assessment - Refund Prediction Model

## 1. Model Overview
- Model: Random Forest Classifier (`models/model_v2.pkl`)
- Task: Predict probability of refund request for a food delivery order
- Threshold: 0.5 (FLAG if probability >= 0.5)

## 2. Performance Summary
- Champion model selected based on ROC-AUC on test set
- See `reports/model_comparison.md` for detailed metrics

## 3. Risks

### 3.1 Data Leakage Risk
- **Risk:** `delay_min`, `delay_ratio` and `actual_delivery_min` are known only after delivery.
- **Impact:** If used at order time, predictions will be overly optimistic.
- **Mitigation:** In production, use only features available at order time, or use predicted ETA. Currently documented as limitation.

### 3.2 Concept Drift
- **Risk:** Customer behaviour, restaurant quality and delivery patterns change over time / festivals / seasons.
- **Impact:** Model performance degrades, false approvals increase.
- **Mitigation:** Retrain monthly, monitor ROC-AUC and refund rate weekly.

### 3.3 Bias / Fairness
- **Risk:** Model uses `city_tier`, `payment_mode` which may correlate with income / region.
- **Impact:** Certain groups may get flagged more often.
- **Mitigation:** Monitor FLAG rate by city_tier and payment_mode. Do not auto-reject on model alone - manual review for high-risk cases.

### 3.4 Threshold Risk
- **Risk:** Fixed threshold 0.5 may not balance cost of false approvals vs false flags.
- **Impact:** Too many manual reviews or too many wrong refunds.
- **Mitigation:** Tune threshold based on business cost. Current policy: >=0.7 auto-reject/manual review, 0.5-0.7 manual review, <0.5 auto-approve.

### 3.5 Missing / Invalid Input
- **Risk:** Missing columns or invalid values can crash prediction.
- **Mitigation:** `validate_input()` in `predict.py` checks amount, rating, delivery_time, payment_method and city_tier. Model input is built with defaults for all expected features.

## 4. Deployment Safeguards
- Human-in-the-loop for FLAG cases
- Log all predictions with probability and decision
- Rollback to previous model version if refund rate spikes
- No auto-reject without manual review

## 5. Conclusion
Model is suitable for assisted decision-making, not fully autonomous rejection. With monitoring and monthly retraining, risk is manageable.