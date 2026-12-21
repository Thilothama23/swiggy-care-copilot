import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_DATA_PATH = os.path.join("data", "processed", "orders_model.csv")
MODEL_OUT_PATH = os.path.join("models", "refund_model.pkl")

DROP_COLS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "distance_band",
    "refund_requested",
]


def prepare_matrices(df: pd.DataFrame):
    df_enc = pd.get_dummies(df, columns=["segment"], prefix="seg", dtype=int)
    feature_cols = [c for c in df_enc.columns if c not in DROP_COLS]
    X = df_enc[feature_cols].astype(float)
    y = df_enc["refund_requested"].astype(int)
    return X, y, feature_cols


def evaluate_predictions(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    cost = fp * 15 + fn * 120
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "cost_inr": int(cost),
    }


def main():
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(MODEL_DATA_PATH)
    X, y, feature_cols = prepare_matrices(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print("Train class counts:", y_train.value_counts().to_dict())
    print("Test class counts:", y_test.value_counts().to_dict())

    always_zero = np.zeros_like(y_test)
    print(f"Always-0 baseline accuracy: {accuracy_score(y_test, always_zero):.4f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    rf_base = RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=42, n_jobs=-1
    )
    xgb_base = XGBClassifier(
        n_estimators=200,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    print("\n=== BASE MODELS (5-Fold Stratified CV ROC AUC vs Test) ===")
    for name, model in [("LogReg", lr_pipe), ("RandomForest", rf_base), ("XGBoost", xgb_base)]:
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        model.fit(X_train, y_train)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        test_prob = model.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test, test_prob, threshold=0.5)
        print(
            f"{name:12s} | Train AUC={train_auc:.4f} | CV AUC={cv_scores.mean():.4f} (+/- {cv_scores.std():.4f}) "
            f"| Gap={train_auc - cv_scores.mean():.4f} | Test P={metrics['precision']:.4f} R={metrics['recall']:.4f} "
            f"F1={metrics['f1']:.4f} AUC={metrics['roc_auc']:.4f}"
        )

    print(f"\nRandomForest OOB score (accuracy): {rf_base.oob_score_:.4f}")

    rf_grid = {
        "n_estimators": [150, 300, 450],
        "max_depth": [6, 10, None],
        "min_samples_leaf": [1, 3, 5],
    }
    gs_rf = GridSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid=rf_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    gs_rf.fit(X_train, y_train)

    xgb_dist = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.7, 0.85, 1.0],
    }
    rs_xgb = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
        param_distributions=xgb_dist,
        n_iter=15,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    rs_xgb.fit(X_train, y_train)

    print("\n=== TUNING RESULTS ===")
    print(f"RF GridSearchCV combos={len(gs_rf.cv_results_['params'])} | Best CV AUC={gs_rf.best_score_:.4f} | Params={gs_rf.best_params_}")
    print(f"XGB RandomizedSearchCV combos=15 | Best CV AUC={rs_xgb.best_score_:.4f} | Params={rs_xgb.best_params_}")

    if rs_xgb.best_score_ >= gs_rf.best_score_:
        champion_name, champion = "XGBoost", rs_xgb.best_estimator_
    else:
        champion_name, champion = "RandomForest", gs_rf.best_estimator_
    print(f"Champion (selected by CV ROC AUC): {champion_name}")

    champ_prob = champion.predict_proba(X_test)[:, 1]
    print("\n=== CHAMPION THRESHOLD & COST TABLE (FP=15 INR, FN=120 INR) ===")
    best_thresh, best_cost = 0.5, float("inf")
    for t in [0.2, 0.3, 0.4, 0.5]:
        m = evaluate_predictions(y_test, champ_prob, threshold=t)
        print(
            f"t={t:.1f} | TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']} "
            f"| P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} | Cost=INR {m['cost_inr']}"
        )
        if m["cost_inr"] < best_cost:
            best_cost = m["cost_inr"]
            best_thresh = t
    print(f"Cheapest threshold: {best_thresh} (INR {best_cost}) -> record as RISK_THRESHOLD in src/predict.py")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    lr_l2 = LogisticRegression(penalty="l2", C=0.1, solver="liblinear", max_iter=1000, random_state=42)
    lr_l1 = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=1000, random_state=42)
    lr_l2.fit(X_train_s, y_train)
    lr_l1.fit(X_train_s, y_train)

    l2_zeros = int((lr_l2.coef_[0] == 0).sum())
    l1_zeros = int((lr_l1.coef_[0] == 0).sum())
    removed_by_l1 = [c for c, w in zip(feature_cols, lr_l1.coef_[0]) if w == 0]
    print(f"\nL2 zero coeffs: {l2_zeros} | L1 zero coeffs (solver=liblinear): {l1_zeros}")
    print("Features removed by L1:", removed_by_l1)

    rf_imp = pd.Series(rf_base.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\n=== RF TOP 10 IMPURITY IMPORTANCES ===")
    print(rf_imp.head(10).round(4))

    perm = permutation_importance(
        rf_base, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
    )
    perm_imp = pd.Series(perm.importances_mean, index=feature_cols).sort_values(ascending=False)
    print("\n=== RF TOP 10 PERMUTATION IMPORTANCES (test ROC AUC) ===")
    print(perm_imp.head(10).round(4))

    joblib.dump(
        {
            "model": champion,
            "model_name": champion_name,
            "feature_cols": feature_cols,
            "risk_threshold": best_thresh,
        },
        MODEL_OUT_PATH,
    )
    print(f"\nSaved champion model artifact to {MODEL_OUT_PATH}")


if __name__ == "__main__":
    main()

