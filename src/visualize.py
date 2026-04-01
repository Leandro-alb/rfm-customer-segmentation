from __future__ import annotations

import pandas as pd
import plotly.express as px


def segment_bubble_chart(df: pd.DataFrame):
    agg = (
        df.groupby("Segment")
        .agg(
            Recency=("Recency", "median"),
            Frequency=("Frequency", "median"),
            Monetary=("Monetary", "median"),
            Customers=("CustomerID", "count"),
        )
        .reset_index()
    )
    return px.scatter(
        agg,
        x="Recency",
        y="Frequency",
        size="Monetary",
        color="Segment",
        hover_name="Segment",
        text="Segment",
        title="Customer Segments",
    )


def score_distribution(df: pd.DataFrame):
    score_counts = df["RFM_Score"].value_counts().reset_index()
    score_counts.columns = ["RFM_Score", "Customers"]
    return px.bar(score_counts, x="RFM_Score", y="Customers", title="RFM Score Distribution")


def monetary_histogram(df: pd.DataFrame):
    return px.histogram(
        df,
        x="Monetary",
        color="Segment",
        nbins=50,
        title="Monetary Distribution by Segment",
    )