# Part B: Refund-risk model - baselines, CV, tuning, threshold, fairness
import pandas as pd
import numpy as np
import json
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier

INP = "data/processed/orders_model.csv"

def get_metrics(y_true, y_pred, y_proba):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }

def main():
    df = pd.read_csv(INP)
    X = df.drop(columns=["refund_requested", "order_id", "customer_id", "order_date", "segment_name"], errors="ignore")
    y = df["refund_requested"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Train counts:", y_train.value_counts().to_dict())
    print("Test counts:", y_test.value_counts().to_dict())

    # Baseline: always predict no refund
    baseline_acc = accuracy_score(y_test, np.zeros(len(y_test)))
    print("Always-no-refund accuracy:", baseline_acc)

    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(include="object").columns.tolist()

    # NaN fix is inside pipeline - no NaN error will come
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer([
        ("num", num_pipe, numeric),
        ("cat", cat_pipe, categorical)
    ])

    models = {
        "logistic": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "random_forest": Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1, oob_score=True))]),
        "xgboost": Pipeline([("pre", pre), ("clf", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", n_jobs=-1))])
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = get_metrics(y_test, pred, proba)
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        results[name]["cv_roc_auc_mean"] = float(cv_scores.mean())
        results[name]["cv_roc_auc_std"] = float(cv_scores.std())
        print(name, results[name])

    # Save best untuned baseline as v1 (logistic)
    joblib.dump(models["logistic"], "models/model_v1.pkl")

    # Tuning: RF GridSearch, XGB RandomizedSearch, scoring = roc_auc
    rf_grid = {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [None, 10, 20], "clf__min_samples_leaf": [1, 2, 4]}
    rf_search = GridSearchCV(models["random_forest"], rf_grid, cv=5, scoring="roc_auc", n_jobs=-1)
    rf_search.fit(X_train, y_train)
    print("RF grid combos:", len(rf_search.cv_results_["params"]), "best:", rf_search.best_params_, "CV:", rf_search.best_score_)

    xgb_dist = {"clf__n_estimators": [100, 200, 300], "clf__max_depth": [3, 4, 6], "clf__learning_rate": [0.05, 0.1, 0.2], "clf__subsample": [0.8, 0.9, 1.0]}
    xgb_search = RandomizedSearchCV(models["xgboost"], xgb_dist, n_iter=10, cv=5, scoring="roc_auc", random_state=42, n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    print("XGB random combos: 10, best:", xgb_search.best_params_, "CV:", xgb_search.best_score_)

    # Champion = higher CV score
    champion = rf_search if rf_search.best_score_ >= xgb_search.best_score_ else xgb_search
    champion_name = "random_forest_tuned" if champion is rf_search else "xgboost_tuned"
    joblib.dump(champion.best_estimator_, "models/model_v2.pkl")
    print("Champion:", champion_name)

    # Threshold cost table on test set for champion
    proba = champion.predict_proba(X_test)[:, 1]
    for th in [0.2, 0.3, 0.4, 0.5]:
        pred = (proba >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
        cost = fp * 15 + fn * 120
        print(f"Threshold {th}: TN={tn} FP={fp} FN={fn} TP={tp} cost={cost} P={precision_score(y_test, pred, zero_division=0):.3f} R={recall_score(y_test, pred, zero_division=0):.3f} F1={f1_score(y_test, pred, zero_division=0):.3f}")

    # L1 vs L2
    for pen, solver in [("l2", "lbfgs"), ("l1", "liblinear")]:
        m = Pipeline([("pre", pre), ("clf", LogisticRegression(penalty=pen, solver=solver, C=1.0, max_iter=1000, class_weight="balanced"))])
        m.fit(X_train, y_train)
        coefs = m.named_steps["clf"].coef_[0]
        print(f"{pen} zero coefs: {(coefs == 0).sum()} / {len(coefs)}")

    # RF OOB + permutation importance
    rf = models["random_forest"]
    print("RF OOB:", rf.named_steps["clf"].oob_score_)
    perm = permutation_importance(champion.best_estimator_, X_test, y_test, scoring="roc_auc", random_state=42, n_repeats=5)
    print("Permutation importance done")

    # Fairness: Metro vs Tier-2 at threshold 0.3
    X_test2 = X_test.copy()
    X_test2["y_true"] = y_test.values
    X_test2["proba"] = proba
    X_test2["pred"] = (proba >= 0.3).astype(int)
        # city_tier is one-hot encoded as city_tier_Metro
    for grp, mask in [("Metro", X_test2["city_tier_Metro"] == 1), ("Tier-2", X_test2["city_tier_Metro"] == 0)]:
        sub = X_test2[mask]
        print(grp, "n=", len(sub), "positives=", int(sub["y_true"].sum()), "pred_risky_share=", float(sub["pred"].mean()), "recall=", float(recall_score(sub["y_true"], sub["pred"], zero_division=0)), "precision=", float(precision_score(sub["y_true"], sub["pred"], zero_division=0)))

    with open("models/metrics.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()