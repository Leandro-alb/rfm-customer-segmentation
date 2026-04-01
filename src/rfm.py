from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import zscore
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def load_transactions() -> pd.DataFrame:
    df = pd.read_parquet(DATA_DIR / "online_retail.parquet")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


def prepare_transactions(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    clean = clean.dropna(subset=["CustomerID", "InvoiceDate"])
    clean = clean[(clean["Quantity"] > 0) & (clean["UnitPrice"] > 0)]
    clean["CustomerID"] = clean["CustomerID"].astype(str)
    clean["Revenue"] = clean["Quantity"] * clean["UnitPrice"]

    numeric_cols = ["Quantity", "UnitPrice", "Revenue"]
    zscores = np.abs(zscore(clean[numeric_cols], nan_policy="omit"))
    clean = clean[(zscores < 5).all(axis=1)]
    return clean


def build_rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )
    return rfm


def score_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    scored = rfm.copy()
    scored["R_Score"] = pd.qcut(scored["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    scored["F_Score"] = pd.qcut(scored["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    scored["M_Score"] = pd.qcut(scored["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    scored["RFM_Score"] = (
        scored["R_Score"].astype(str) + scored["F_Score"].astype(str) + scored["M_Score"].astype(str)
    )
    return scored


def cluster_segments(rfm: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    clustered = rfm.copy()
    transformed = np.log1p(clustered[["Recency", "Frequency", "Monetary"]])
    scaled = StandardScaler().fit_transform(transformed)
    model = AgglomerativeClustering(n_clusters=n_clusters)
    clustered["Cluster"] = model.fit_predict(scaled)

    summary = (
        clustered.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
        .median()
        .sort_values(["Monetary", "Frequency"], ascending=False)
        .reset_index()
    )
    labels = {
        int(summary.iloc[0]["Cluster"]): "Champions",
        int(summary.iloc[1]["Cluster"]): "Loyal Customers",
        int(summary.iloc[2]["Cluster"]): "Promising",
        int(summary.iloc[3]["Cluster"]): "At Risk",
    }
    clustered["Segment"] = clustered["Cluster"].map(labels).fillna("Others")
    return clustered
