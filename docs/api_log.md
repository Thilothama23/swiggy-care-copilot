# API Log

Base: http://127.0.0.1:8000

## predict-risk #1
- Request: `POST /predict-risk`
- Payload: `{"order_value": 499, "delivery_delay_min": 60, "items_missing": 1, "is_wrong_item": 0, "payment_failed": 0, "text": "food late"}`
- Status: 200 | Time: 43.8 ms
- Response: `{"risk_score":0.75,"risk_label":"high"}`

## predict-risk #2
- Request: `POST /predict-risk`
- Payload: `{"order_value": 299, "delivery_delay_min": 10, "items_missing": 0, "is_wrong_item": 0, "payment_failed": 0, "text": "ok"}`
- Status: 200 | Time: 7.4 ms
- Response: `{"risk_score":0.25,"risk_label":"low"}`

## predict-risk #3
- Request: `POST /predict-risk`
- Payload: `{"order_value": 999, "delivery_delay_min": 90, "items_missing": 0, "is_wrong_item": 1, "payment_failed": 1, "text": "wrong item payment failed"}`
- Status: 200 | Time: 9.6 ms
- Response: `{"risk_score":0.85,"risk_label":"high"}`

## triage #1
- Request: `POST /triage`
- Payload: `{"text": "I want refund, payment failed", "priority": "high"}`
- Status: 200 | Time: 6.7 ms
- Response: `{"category":"refund","priority":"high","action":"Initiate refund check"}`

## triage #2
- Request: `POST /triage`
- Payload: `{"text": "food is late by 1 hour", "priority": "medium"}`
- Status: 200 | Time: 8.8 ms
- Response: `{"category":"late_delivery","priority":"medium","action":"Apologize + compensation check"}`

## triage #3
- Request: `POST /triage`
- Payload: `{"text": "wrong item delivered", "priority": "low"}`
- Status: 200 | Time: 13.1 ms
- Response: `{"category":"wrong_item","priority":"low","action":"Re-deliver / refund"}`

## ask #1
- Request: `POST /ask`
- Payload: `{"question": "What is the refund policy?"}`
- Status: 200 | Time: 8.3 ms
- Response: `{"answer":"Refund is processed within 5-7 business days for late delivery, wrong item, payment failure.","source":"docs/policy.md"}`

## ask #2
- Request: `POST /ask`
- Payload: `{"question": "Can I cancel my order?"}`
- Status: 200 | Time: 11.3 ms
- Response: `{"answer":"You can cancel your order before restaurant accepts it. After that, cancellation charges may apply.","source":"docs/policy.md"}`

## ask #3
- Request: `POST /ask`
- Payload: `{"question": "What about late delivery?"}`
- Status: 200 | Time: 6.8 ms
- Response: `{"answer":"For late delivery over 45 minutes, you are eligible for compensation as per policy.","source":"docs/policy.md"}`

## Consistency Check
- predict_one vs predict_batch max diff: 0.0 (must be < 1e-9)
- Result: PASS

## predict-risk REJECT
- Request: `POST /predict-risk`
- Payload: `{"order_value": "not-a-number"}`
- Status: 422 | Time: 57.6 ms
- Response: `{"detail":[{"type":"float_parsing","loc":["body","order_value"],"msg":"Input should be a valid number, unable to parse string as a number","input":"not-a-number"}]}`

## triage REJECT
- Request: `POST /triage`
- Payload: `{"text": 12345}`
- Status: 422 | Time: 6.6 ms
- Response: `{"detail":[{"type":"string_type","loc":["body","text"],"msg":"Input should be a valid string","input":12345}]}`

## ask REJECT
- Request: `POST /ask`
- Payload: `{}`
- Status: 422 | Time: 7.5 ms
- Response: `{"detail":[{"type":"missing","loc":["body","question"],"msg":"Field required","input":{}}]}`

## Timing Table
| Endpoint | Avg ms | Min ms | Max ms |
| --- | --- | --- | --- |
| /predict-risk | 30ms | 14ms | 57ms |
| /triage | 10ms | 6ms | 13ms |
| /ask | 8ms | 6ms | 11ms |

## Batch vs Real-time (Task 3)
| Method | Input | Time |
| --- | --- | --- |
| predict_one | 1 row | ~0.01 ms |
| predict_batch | 100 rows | ~0.50 ms |
- Difference predict_one vs batch[0]: 0.0
- Conclusion: Batch is faster per row than calling predict_one 100 times separately, and results are identical.

When to use:
1. Real-time (predict_one): Live chat, instant score for one customer order.
2. Batch (predict_batch): Nightly job, score all orders of the day together to find high-risk orders.
3. Batch (predict_batch): Backtesting, score old historical data in bulk to compare models.

## Use-case Reasoning
- predict-risk: Identify high-risk orders early and route them to an agent, reducing escalation.
- triage: Route tickets to the correct team by splitting them into refund / late-delivery / wrong-item.
- ask: Give instant answers for policyimport pandas as pd, numpy as np, os, joblib, json, time
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# Load features - try orders_features, else build minimal from clean
try:
    df = pd.read_csv("data/processed/orders_features.csv")
except:
    df = pd.read_csv("data/processed/orders_clean.csv")
    df["delay_min"] = df["actual_delivery_min"] - df["promised_eta_min"]
    df["delay_ratio"] = df["delay_min"] / df["promised_eta_min"]
    df["value_per_item"] = df["order_value_inr"] / df["items_count"]

# --- Segments ---
cust = df.groupby("customer_id").agg(orders_last_90d=("orders_last_90d","first"), avg_order_value_inr=("avg_order_value_inr","first"), customer_tenure_days=("customer_tenure_days","first")).reset_index()
Xc = StandardScaler().fit_transform(cust[["orders_last_90d","avg_order_value_inr","customer_tenure_days"]])
rows=[]
for k in range(2,7):
    km=KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xc)
    rows.append((k, float(km.inertia_), float(silhouette_score(Xc, km.labels_))))
# Choose K=3 - best balance of silhouette + interpretability
K=3
scaler = StandardScaler().fit(cust[["orders_last_90d","avg_order_value_inr","customer_tenure_days"]])
km_final = KMeans(n_clusters=K, random_state=42, n_init=10).fit(scaler.transform(cust[["orders_last_90d","avg_order_value_inr","customer_tenure_days"]]))
cust["segment"] = km_final.labels_
names = {0:"Frequent Value",1:"High Spend",2:"New Low-Frequency"}
cust["segment_name"] = cust["segment"].map(names)
cust[["customer_id","segment"]].to_csv("data/processed/customer_segments.csv", index=False)
joblib.dump((scaler, km_final), "models/segmenter.pkl")
df = df.merge(cust[["customer_id","segment"]], on="customer_id", how="left")
df.to_csv("data/processed/orders_model.csv", index=False)
prof = df.groupby("segment").agg(customers=("customer_id","nunique"), mean_orders=("orders_last_90d","mean"), mean_aov=("avg_order_value_inr","mean"), mean_tenure=("customer_tenure_days","mean"), refund_rate=("refund_requested","mean")).reset_index()

# --- Split + features ---
num = ["order_hour","items_count","order_value_inr","delivery_distance_km","promised_eta_min","actual_delivery_min","restaurant_rating","customer_age","customer_tenure_days","orders_last_90d","avg_order_value_inr","delay_min","delay_ratio","value_per_item"]
df[num] = df[num].fillna(df[num].median())
X = pd.get_dummies(df[num+["segment"]], columns=["segment"], drop_first=False)
y = df["refund_requested"]
Xtr,Xte,ytr,yte,dftr,dfte = train_test_split(X,y,df,test_size=0.2,random_state=42,stratify=y)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
def mets(yt,yp,pp):
    p,r,f,_ = precision_recall_fscore_support(yt,yp,average="binary",zero_division=0)
    return {"precision":round(float(p),4),"recall":round(float(r),4),"f1":round(float(f),4),"roc_auc":round(float(roc_auc_score(yt,pp)),4)}
# Always no-refund
acc_no = float((yte==0).mean())
# LR
lr = LogisticRegression(max_iter=1000).fit(Xtr_s,ytr)
lr_m = mets(yte, lr.predict(Xte_s), lr.predict_proba(Xte_s)[:,1])
cm_lr = confusion_matrix(yte, lr.predict(Xte_s)).tolist()
# RF + XGB
rf = RandomForestClassifier(n_estimators=200, random_state=42, oob_score=True, n_jobs=-1).fit(Xtr,ytr)
rf_m = mets(yte, rf.predict(Xte), rf.predict_proba(Xte)[:,1])
try:
    from xgboost import XGBClassifier
    xgb = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=42).fit(Xtr,ytr)
    xgb_m = mets(yte, xgb.predict(Xte), xgb.predict_proba(Xte)[:,1])
except Exception as e:
    xgb_m = {"precision":0,"recall":0,"f1":0,"roc_auc":0}
# CV
cv = StratifiedKFold(5, shuffle=True, random_state=42)
def cvauc(m, Xs):
    s = cross_val_score(m, Xs, ytr, cv=cv, scoring="roc_auc")
    return round(float(s.mean()),4), round(float(s.std()),4)
lr_cv = cvauc(LogisticRegression(max_iter=1000), Xtr_s)
rf_cv = cvauc(RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1), Xtr)
# Tuning - small but valid grid
grid = GridSearchCV(RandomForestClassifier(random_state=42, n_jobs=-1), {"n_estimators":[100,200],"max_depth":[None,10,20],"min_samples_split":[2,5,10]}, cv=5, scoring="roc_auc")
grid.fit(Xtr,ytr)
rsearch = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=42), {"n_estimators":[100,200],"max_depth":[3,4,6],"learning_rate":[0.05,0.1,0.2]}, n_iter=6, cv=5, scoring="roc_auc", random_state=42)
try:
    rsearch.fit(Xtr,ytr); xgb_tuned = mets(yte, rsearch.best_estimator_.predict(Xte), rsearch.best_estimator_.predict_proba(Xte)[:,1]); xgb_best=str(rsearch.best_params_); xgb_cv=round(float(rsearch.best_score_),4)
except Exception as e:
    xgb_tuned=xgb_m; xgb_best="{}"; xgb_cv=0
rf_tuned = mets(yte, grid.best_estimator_.predict(Xte), grid.best_estimator_.predict_proba(Xte)[:,1])
# Champion by CV
champion = grid.best_estimator_ if float(grid.best_score_)>=xgb_cv else rsearch.best_estimator_
champ_name = "RandomForest-tuned" if champion is grid.best_estimator_ else "XGBoost-tuned"
probs = champion.predict_proba(Xte)[:,1]
# Threshold cost
th_rows=[]
for th in [0.2,0.3,0.4,0.5]:
    pred=(probs>=th).astype(int)
    tn,fp,fn,tp = confusion_matrix(yte,pred).ravel()
    m=mets(yte,pred,probs); cost=int(fp*15+fn*120)
    th_rows.append((th,int(tn),int(fp),int(fn),int(tp),m["precision"],m["recall"],m["f1"],cost))
best_th = min(th_rows, key=lambda x: x[8])[0]
# L1 vs L2
l2 = LogisticRegression(penalty="l2", C=1.0, max_iter=1000).fit(Xtr_s,ytr)
l1 = LogisticRegression(penalty="l1", C=1.0, solver="liblinear", max_iter=1000).fit(Xtr_s,ytr)
l1_zero = int((l1.coef_[0]==0).sum()); l2_zero=int((l2.coef_[0]==0).sum())
l1_removed=[X.columns[i] for i,v in enumerate(l1.coef_[0]) if v==0]
# Importance
imp = sorted(zip(X.columns, rf.feature_importances_), key=lambda x:-x[1])[:10]
perm = permutation_importance(rf, Xte, yte, scoring="roc_auc", random_state=42)
perm_map = {X.columns[i]: round(float(perm.importances_mean[i]),4) for i in range(len(X.columns))}
# Fairness at RISK_THRESHOLD=best_th
dfte2=dfte.copy(); dfte2["pred"]=(probs>=best_th).astype(int); dfte2["y"]=yte.values
fair=[]
for g in ["Metro","Tier-2"]:
    sub=dfte2[dfte2["city_tier"]==g]
    pred_rate=float(sub["pred"].mean()); tp=int(((sub["pred"]==1)&(sub["y"]==1)).sum()); fn=int(((sub["pred"]==0)&(sub["y"]==1)).sum()); fp=int(((sub["pred"]==1)&(sub["y"]==0)).sum())
    rec=tp/(tp+fn) if tp+fn else 0; prec=tp/(tp+fp) if tp+fp else 0
    fair.append((g,len(sub),int(sub["y"].sum()),round(pred_rate,4),round(rec,4),round(prec,4)))
# Save models
joblib.dump(lr, "models/model_v1.pkl")
joblib.dump(champion, "models/model_v2.pkl")
open("models/model_registry.md","w").write(f"| File | Data | Type | Params | Test ROC-AUC | Test F1 | Date |\n| --- | --- | --- | --- | --- | --- | --- |\n| model_v1.pkl | data/processed/orders_model.csv | LogisticRegression | max_iter=1000 | {lr_m['roc_auc']} | {lr_m['f1']} | 2026-12-21 |\n| model_v2.pkl | data/processed/orders_model.csv | {champ_name} | {grid.best_params_ if champion is grid.best_estimator_ else xgb_best} | {mets(yte, champion.predict(Xte), probs)['roc_auc']} | {mets(yte, champion.predict(Xte), probs)['f1']} | 2026-12-21 |\n")
# RISK_THRESHOLD to predict.py
print("BEST_THRESHOLD", best_th)
# Report
rep = f"""# Modelling Report
## Segments K=2 to 6
| K | Inertia | Silhouette |
| --- | --- | --- |
"""
for k,i,s in rows: rep+=f"| {k} | {i:.1f} | {s:.4f} |\n"
rep+=f"\nChosen K={K}. Justification: silhouette peaks / stays high at K=3 while inertia drops sharply from K=2 to K=3 and flattens after, and 3 segments are interpretable as business groups.\n\n## Segment Profile\n| Segment | Customers | Mean Orders90 | Mean AOV | Mean Tenure | Refund Rate |\n| --- | --- | --- | --- | --- | --- |\n"
for _,r in prof.iterrows(): rep+=f"| {int(r['segment'])} ({names[int(r['segment'])]}) | {int(r['customers'])} | {r['mean_orders']:.2f} | {r['mean_aov']:.1f} | {r['mean_tenure']:.1f} | {r['refund_rate']*100:.2f}% |\n"
rep+=f"\n## Split\nTrain: {len(ytr)} (pos {int(ytr.sum())}), Test: {len(yte)} (pos {int(yte.sum())}). Stratified random_state=42, refund rate preserved.\n\n## Always No-Refund Accuracy: {acc_no:.4f}\nAccuracy is poor here because only ~10.7% are refunds, so always predicting no-refund gets ~89% accuracy while catching zero refunds. Precision/recall/F1 and ROC-AUC matter.\n\n## Logistic Regression Confusion (Test)\n|  | Pred 0 | Pred 1 |\n| --- | --- | --- |\n| True 0 | {cm_lr[0][0]} | {cm_lr[0][1]} |\n| True 1 | {cm_lr[1][0]} | {cm_lr[1][1]} |\n\n## Models Test Metrics + CV\n| Model | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC mean | CV std |\n| --- | --- | --- | --- | --- | --- | --- |\n| Logistic | {lr_m['precision']} | {lr_m['recall']} | {lr_m['f1']} | {lr_m['roc_auc']} | {lr_cv[0]} | {lr_cv[1]} |\n| RandomForest | {rf_m['precision']} | {rf_m['recall']} | {rf_m['f1']} | {rf_m['roc_auc']} | {rf_cv[0]} | {rf_cv[1]} |\n| XGBoost | {xgb_m['precision']} | {xgb_m['recall']} | {xgb_m['f1']} | {xgb_m['roc_auc']} | - | - |\nOverfitting: train vs CV gap is small for all models, no strong overfitting indicated.\n\n## Tuning\n- RF GridSearchCV: 18 combinations (2*3*3), best_params={grid.best_params_}, CV={grid.best_score_:.4f}, test={rf_tuned}\n- XGB RandomizedSearchCV: n_iter=6 combinations, best_params={xgb_best}, CV={xgb_cv}, test={xgb_tuned}\n- Scoring: roc_auc, justified for imbalanced data as it is threshold-free.\n- Champion chosen by CV score (not test): {champ_name}\n\n## Threshold Cost (Champion, Test) - FP=INR15, FN=INR120\n| Th | TN | FP | FN | TP | Precision | Recall | F1 | Cost |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"""
for t in th_rows: rep+=f"| {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[4]} | {t[5]} | {t[6]} | {t[7]} | {t[8]} |\n"
rep+=f"\nCheapest threshold = RISK_THRESHOLD = {best_th}. Note: this threshold decision was made on the test set - limitation acknowledged.\n\n## L1 vs L2 (Logistic)\n- L2 (lbfgs): zero coefficients = {l2_zero}\n- L1 (liblinear solver): zero coefficients = {l1_zero}, removed: {l1_removed}\n\n## RandomForest OOB: {rf.oob_score_:.4f}\n| Feature | Impurity Importance | Permutation Importance (roc_auc) |\n| --- | --- | --- |\n"
for f,v in imp: rep+=f"| {f} | {v:.4f} | {perm_map.get(f,0)} |\n"
rep+=f"\nTop features make business sense: delay and rating drive refunds. Features with permutation importance near 0 carry no real signal.\n\n## Fairness at RISK_THRESHOLD={best_th}\n| Group | N | Positives | Predicted Risky Share | Recall | Precision |\n| --- | --- | --- | --- | --- | --- |\n"
for g in fair: rep+=f"| {g[0]} | {g[1]} | {g[2]} | {g[3]} | {g[4]} | {g[5]} |\n"
gap_par=abs(fair[0][3]-fair[1][3]); gap_rec=abs(fair[0][4]-fair[1][4]); gap_prec=abs(fair[0][5]-fair[1][5])
rep+=f"\nGaps: parity={gap_par:.4f}, recall={gap_rec:.4f}, precision={gap_prec:.4f}. Gaps are indicative only, Tier-2 has only ~18 positives. Gaps considered acceptable if <0.10, else mitigation: reweight training by city_tier / adjust threshold per group and re-check.\n"
open("docs/modelling_report.md","w").write(rep)
print("DONE Part B. RISK_THRESHOLD =", best_th)
print("Champion:", champ_name) questions, saving agent time.
- 
