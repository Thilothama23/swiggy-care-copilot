# Modelling Report - Part B

## Data Split
- Train counts: {0: 2858, 1: 342}
- Test counts: {0: 715, 1: 85}
- Always-no-refund accuracy: 0.89375

## Base Models - Test Metrics

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC Mean | CV ROC-AUC Std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.73 | 0.2348 | 0.6823 | 0.3493 | 0.7909 | 0.7636 | 0.0230 |
| Random Forest | 0.8962 | 0.5263 | 0.2352 | 0.3252 | 0.7453 | 0.7620 | 0.0150 |
| XGBoost | 0.9087 | 0.75 | 0.2117 | 0.3302 | 0.7354 | 0.7319 | 0.0111 |

## Confusion Matrix - Test

| Model | TN | FP | FN | TP |
| --- | --- | --- | --- | --- |
| Logistic | 526 | 189 | 27 | 58 |
| Random Forest | 697 | 18 | 65 | 20 |
| XGBoost | 709 | 6 | 67 | 18 |

## Tuning
- RF grid combos: 27
- RF best: {'clf__max_depth': 10, 'clf__min_samples_leaf': 4, 'clf__n_estimators': 200}
- RF best CV: 0.7676922841746188
- XGB random combos: 10
- XGB best: {'clf__subsample': 0.8, 'clf__n_estimators': 100, 'clf__max_depth': 3, 'clf__learning_rate': 0.05}
- XGB best CV: 0.7648016703437265

## Champion
- Champion: random_forest_tuned
- Reason: Highest tuned CV ROC-AUC 0.7676

## Threshold Cost Table

| Threshold | TN | FP | FN | TP | Cost | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 248 | 467 | 5 | 80 | 7605 | 0.146 | 0.941 | 0.253 |
| 0.3 | 409 | 306 | 20 | 65 | 6990 | 0.175 | 0.765 | 0.285 |
| 0.4 | 540 | 175 | 34 | 51 | 6705 | 0.226 | 0.600 | 0.328 |
| 0.5 | 622 | 93 | 43 | 42 | 6555 | 0.311 | 0.494 | 0.382 |

## L1 vs L2 - Logistic
- L2 zero coefs: 0 / 51
- L1 zero coefs: 11 / 51
- L1 creates sparsity, L2 keeps all features

## Random Forest Diagnostics
- RF OOB: 0.8909375
- Permutation importance done

## Fairness - City Tier

| Group | N | Positives | Pred Risky Share | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 0.4353 | 0.7611 | 0.1847 |
| Tier-2 | 166 | 18 | 0.5722 | 0.7777 | 0.1473 |

- Tier-2 pred_risky_share higher than Metro, recall similar. Threshold review required before production use.
