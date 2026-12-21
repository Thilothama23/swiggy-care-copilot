# Modelling Report (Part B)

## 1. Customer Segmentation (K-Means)
- **Clustering features:** `orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days` (standardized with `StandardScaler` in `src/segments.py`).
- **Evaluation (`K = 2` to `6`, `random_state=42`):** Paste the exact `Inertia` and `Silhouette` rows printed under `=== K-MEANS EVALUATION ===` in your terminal.
- **Chosen `K` & business labels:**
  - `K = 3` (configured in `src/segments.py`).
  - Segment 0 / 1 / 2: Paste the exact `mean` metrics, `n_customers`, and `refund_rate_pct` printed under `=== SEGMENT PROFILE ===` along with business labels (for example: *Steady Core*, *High-Value Occasional*, *Delay-Prone / At-Risk*).
- **Saved artifacts:** `data/processed/customer_segments.csv`, `data/processed/orders_model.csv`, `models/segmenter.pkl`.

## 2. Refund-Risk Models & Tuning
- **Split & baseline:** Stratified `80/20` train/test split (`random_state=42`), compared against an always-0 dummy baseline.
- **Models evaluated:** Logistic Regression (`StandardScaler` pipeline), Random Forest (`oob_score=True`), and XGBoost using 5-fold `StratifiedKFold` CV ROC AUC.
- **Hyperparameter tuning:** `GridSearchCV` for Random Forest and `RandomizedSearchCV` (`n_iter=15`) for XGBoost. Paste the exact CV ROC AUC scores and `best_params_` from your `python src/train.py` terminal output.
- **Champion model:** Selected by highest CV ROC AUC and saved to `models/refund_model.pkl`[cite: 5].

## 3. Threshold & Cost Optimization
- **Cost function:** `cost = FP * 15 + FN * 120` (INR). Missed refunds (`FN`) are 8x costlier than unnecessary care checks (`FP`), so threshold tuning prioritizes lowering `FN` over raw `0.5` accuracy.
- **Threshold table:** Paste the exact `t = 0.2, 0.3, 0.4, 0.5` lines (`TN`, `FP`, `FN`, `TP`, `P`, `R`, `F1`, `Cost`) and record the cheapest threshold as `RISK_THRESHOLD` in `src/predict.py`.

## 4. Regularization & Feature Importance
- **L2 vs L1 (`C=0.1`, `solver=liblinear`):** L2 had `0` zero coefficients, while L1 zeroed out `24` features — including `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `seg_0`, `seg_1`, and `seg_2`[cite: 5].

### Random Forest Top 10 Impurity Importances
| Feature | Importance |
| :--- | :---: |
| `delay_min` | 0.1875 |
| `delay_ratio` | 0.1054 |
| `actual_delivery_min` | 0.0894 |
| `value_per_item` | 0.0567 |
| `delivery_distance_km` | 0.0563 |
| `order_value_inr` | 0.0558 |
| `avg_order_value_inr` | 0.0534 |
| `restaurant_rating` | 0.0529 |
| `customer_tenure_days` | 0.0528 |
| `promised_eta_min` | 0.0475 |[cite: 5]

### Random Forest Top 10 Permutation Importances (Test ROC AUC)
| Feature | Importance |
| :--- | :---: |
| `delay_ratio` | 0.0418 |
| `delay_min` | 0.0397 |
| `restaurant_rating` | 0.0208 |
| `actual_delivery_min` | 0.0116 |
| `orders_last_90d` | 0.0054 |
| `customer_tenure_days` | 0.0047 |
| `customer_age` | 0.0034 |
| `membership_level_code` | 0.0027 |
| `seg_1` | 0.0017 |
| `cuisine_category_South Indian` | 0.0014 |[cite: 5]

- **Key takeaway:** Delivery delay signals (`delay_ratio`, `delay_min`, `actual_delivery_min`) and `restaurant_rating` drive refund risk far more than raw order value alone[cite: 5].