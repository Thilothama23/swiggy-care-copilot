# Model Registry

## model_v1
- Model: Random Forest - base
- Accuracy: 0.8962
- Precision: 0.5263
- Recall: 0.2352
- F1: 0.3252
- ROC-AUC: 0.7453
- CV ROC-AUC: 0.7620
- Status: Baseline

## model_v2
- Model: random_forest_tuned
- Best Params: {'clf__max_depth': 10, 'clf__min_samples_leaf': 4, 'clf__n_estimators': 200}
- Tuned CV ROC-AUC: 0.7676922841746188
- RF OOB: 0.8909375
- File: models/model_v2.pkl
- Status: Champion