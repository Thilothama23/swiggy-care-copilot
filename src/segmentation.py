# Part B: Customer segmentation - KMeans
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
INP = "data/processed/features.csv"
OUT = "data/processed/segmented.csv"
def main():
    df = pd.read_csv(INP)
    cols = ["avg_order_value_inr","orders_last_90d","customer_tenure_days"]
    cols = [c for c in cols if c in df.columns]
    X = df[cols].fillna(0)
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    df["segment"] = km.fit_predict(Xs)
    df.to_csv(OUT, index=False)
    print(df["segment"].value_counts().sort_index())
    print("Saved to", OUT)
if __name__ == "__main__":
    main()