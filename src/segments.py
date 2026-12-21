import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")
MODEL_DATA_PATH = os.path.join("data", "processed", "orders_model.csv")
SEGMENTS_MAP_PATH = os.path.join("data", "processed", "customer_segments.csv")
SEGMENTER_MODEL_PATH = os.path.join("models", "segmenter.pkl")

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    return (
        orders_df.groupby("customer_id", as_index=False)[SEG_COLS]
        .first()
        .reset_index(drop=True)
    )


def evaluate_kmeans(X_scaled, k_range=range(2, 7), random_state: int = 42) -> list[dict]:
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        results.append({"k": k, "inertia": float(km.inertia_), "silhouette": float(sil)})
    return results


def main(chosen_k: int = 3):
    os.makedirs("models", exist_ok=True)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)

    orders = pd.read_csv(FEATURES_PATH)
    customers = build_customer_table(orders)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customers[SEG_COLS])

    scores = evaluate_kmeans(X_scaled)
    print("=== K-MEANS EVALUATION ===")
    for row in scores:
        print(f"K={row['k']} | Inertia={row['inertia']:.2f} | Silhouette={row['silhouette']:.4f}")

    km_final = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    customers["segment"] = km_final.fit_predict(X_scaled)

    orders_model = orders.merge(customers[["customer_id", "segment"]], on="customer_id", how="left")
    orders_model.to_csv(MODEL_DATA_PATH, index=False)
    customers[["customer_id", "segment"]].to_csv(SEGMENTS_MAP_PATH, index=False)

    joblib.dump({"scaler": scaler, "kmeans": km_final, "features": SEG_COLS}, SEGMENTER_MODEL_PATH)

    profile = (
        customers.groupby("segment")[SEG_COLS]
        .mean()
        .round(2)
        .assign(
            n_customers=customers.groupby("segment")["customer_id"].count(),
            refund_rate_pct=(
                orders_model.groupby("segment")["refund_requested"].mean() * 100
            ).round(2),
        )
    )
    print("\n=== SEGMENT PROFILE ===")
    print(profile)


if __name__ == "__main__":
    main(chosen_k=3)