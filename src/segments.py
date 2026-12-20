# Part B: Customer segmentation - KMeans
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

INP = "data/processed/orders_features.csv"
MODEL_OUT = "data/processed/orders_model.csv"
MAP_OUT = "data/processed/customer_segments.csv"
SEGMENTER_OUT = "models/segmenter.pkl"

SEGMENT_NAMES = {
    0: "Frequent Low Spenders",
    1: "High Value Regulars",
    2: "New Low Activity",
    3: "Loyal Mid Spenders",
}

def main():
    df = pd.read_csv(INP)

    cust = df.groupby("customer_id").agg(
        orders_last_90d=("orders_last_90d", "max"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "max")
    ).reset_index()

    cols = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(cust[cols])

    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(Xs)
        print(f"K={k}, inertia={km.inertia_:.1f}, silhouette={silhouette_score(Xs, labels):.4f}")

    final_km = KMeans(n_clusters=4, random_state=42, n_init=10)
    cust["segment"] = final_km.fit_predict(Xs)
    cust["segment_name"] = cust["segment"].map(SEGMENT_NAMES)

    refund = df.groupby("customer_id")["refund_requested"].mean().rename("refund_rate")
    profile = cust.join(refund, on="customer_id")
    print(profile.groupby(["segment", "segment_name"])[cols + ["refund_rate"]].mean())
    print(profile.groupby("segment").size())

    cust[["customer_id", "segment", "segment_name"]].to_csv(MAP_OUT, index=False)
    joblib.dump({"scaler": scaler, "kmeans": final_km, "names": SEGMENT_NAMES}, SEGMENTER_OUT)

    merged = df.merge(cust[["customer_id", "segment", "segment_name"]], on="customer_id", how="left")
    merged.to_csv(MODEL_OUT, index=False)
    print("Saved to", MODEL_OUT, MAP_OUT, SEGMENTER_OUT)

if __name__ == "__main__":
    main()