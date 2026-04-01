# %%
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
sys.path.append(str(PROJECT_ROOT / "src"))

# %%
from download_data import main as download_data
from rfm import cluster_segments, load_transactions, prepare_transactions, build_rfm_table, score_rfm
from visualize import monetary_histogram, score_distribution, segment_bubble_chart

# %%
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
DATA_PATH = PROJECT_ROOT / "data" / "online_retail.parquet"

# %%
if not DATA_PATH.exists():
    download_data()

# %%
transactions = load_transactions()
clean_transactions = prepare_transactions(transactions)
rfm = build_rfm_table(clean_transactions)
rfm_scored = score_rfm(rfm)
rfm_segmented = cluster_segments(rfm_scored)
rfm_segmented.to_csv(ARTIFACT_DIR / "rfm_segments.csv", index=False)
rfm_segmented.head()

# %%
segment_summary = (
    rfm_segmented.groupby("Segment")[["Recency", "Frequency", "Monetary"]]
    .median()
    .sort_values("Monetary", ascending=False)
)
segment_summary

# %%
fig1 = segment_bubble_chart(rfm_segmented)
fig2 = score_distribution(rfm_segmented)
fig3 = monetary_histogram(rfm_segmented)

fig1.write_html(ARTIFACT_DIR / "segment_bubble_chart.html")
fig2.write_html(ARTIFACT_DIR / "score_distribution.html")
fig3.write_html(ARTIFACT_DIR / "monetary_histogram.html")

if os.getenv("SHOW_PLOTS") == "1":
    fig1.show()
    fig2.show()
    fig3.show()
