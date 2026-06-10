"""
=============================================================
  Synent Technologies - Data Science Internship
  Task 6: Customer Segmentation using K-Means Clustering
  Dataset: Store Customers Dataset (store_customers.csv)
  Intern: Leena Chekuri
=============================================================
  Internship Workflow:
    Step 1 >> Data Cleaning
    Step 2 >> Exploratory Data Analysis
    Step 3 >> Visualization
    Step 4 >> Modeling (K-Means Clustering)  <-- YOU ARE HERE
=============================================================
  Objectives:
    1. Data Preprocessing
    2. Find Optimal Clusters (Elbow Method)
    3. Apply K-Means Clustering
    4. Visualize Customer Segments
    5. Insights per Cluster
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATH FIX: Always locate dataset relative to THIS script file
# ─────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(SCRIPT_DIR, "store_customers.csv")
OUTPUT_DIR   = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════
#  SYNENT INTERNSHIP PROCESS BANNER
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 65)
print("       SYNENT TECHNOLOGIES - DATA SCIENCE INTERNSHIP")
print("=" * 65)
print("  Intern    : Leena Chekuri")
print("  Task      : Task 6 - Customer Segmentation (K-Means)")
print("  Dataset   : Store Customers Dataset (store_customers.csv)")
print("  Tool      : Python (VS Code)")
print("=" * 65)
print()
print("  INTERNSHIP WORKFLOW:")
print("  [1] Data Cleaning              -- COMPLETED")
print("  [2] Exploratory Data Analysis  -- COMPLETED")
print("  [3] Visualization              -- COMPLETED")
print("  [4] Modeling / Clustering      <-- YOU ARE HERE")
print("=" * 65)
print()

# ═══════════════════════════════════════════════════════════════
#  PHASE 1: LOAD DATASET
# ═══════════════════════════════════════════════════════════════
print(">>> PHASE 1: LOADING DATASET")
print("-" * 65)
print(f"  Source : {DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

# Normalize column names (handle different Kaggle versions)
df.columns = df.columns.str.strip()
if "Genre" in df.columns:
    df.rename(columns={"Genre": "Gender"}, inplace=True)
if "Annual Income (k$)" in df.columns:
    df.rename(columns={"Annual Income (k$)": "AnnualIncome"}, inplace=True)
if "Spending Score (1-100)" in df.columns:
    df.rename(columns={"Spending Score (1-100)": "SpendingScore"}, inplace=True)

print(f"  Shape  : {df.shape[0]} rows x {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}")
print()
print("  FIRST 5 ROWS (RAW DATA):")
print(df.head().to_string(index=False))

# ═══════════════════════════════════════════════════════════════
#  PHASE 2: DATA PREPROCESSING
# ═══════════════════════════════════════════════════════════════
print()
print(">>> PHASE 2: DATA PREPROCESSING")
print("-" * 65)

# Missing values check
missing = df.isnull().sum()
print(f"  Missing values before cleaning: {missing.sum()}")
for col in df.columns:
    if missing[col] > 0:
        print(f"  [!] {col:<20}: {missing[col]} missing")

# Drop rows missing critical clustering columns
before_drop = len(df)
df.dropna(subset=["AnnualIncome", "SpendingScore"], inplace=True)
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Gender"] = df["Gender"].fillna("Unknown")
print(f"  [OK] Dropped {before_drop - len(df)} rows missing Income/Score")
print(f"  [OK] Age filled with median for remaining missing")
print(f"  Total rows after cleaning: {len(df)}")

# Encode Gender: handles both M/F and Male/Female formats
df["Gender_Encoded"] = df["Gender"].map(
    {"Male": 0, "Female": 1, "M": 0, "F": 1}
).fillna(-1).astype(int)
print(f"  [OK] Gender  -> M/Male=0, F/Female=1 (encoded)")

# Summary stats of key columns
print()
num_cols = ["Age", "AnnualIncome", "SpendingScore"]
print(f"  {'Column':<16} {'Min':>8} {'Max':>8} {'Mean':>8} {'Median':>8}")
print(f"  {'-'*16} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for col in num_cols:
    print(f"  {col:<16} {df[col].min():>8.1f} {df[col].max():>8.1f}"
          f" {df[col].mean():>8.1f} {df[col].median():>8.1f}")

print()
gender_counts = df["Gender"].value_counts()
pgender_counts = df["Gender"].value_counts()
female_key = "F" if "F" in gender_counts.index else "Female"
male_key   = "M" if "M" in gender_counts.index else "Male"
female_n   = gender_counts.get(female_key, 0)
male_n     = gender_counts.get(male_key,   0)
max_label  = "[MAX]" if female_n >= male_n else ""
min_label  = "[MAX]" if male_n > female_n else ""
print(f"  - Female : {female_n} customers {max_label if female_n >= male_n else ''}")
print(f"  - Male   : {male_n} customers {min_label if male_n > female_n else ''}")

# ═══════════════════════════════════════════════════════════════
#  PHASE 3: ELBOW METHOD (Find Optimal K)
# ═══════════════════════════════════════════════════════════════
print()
print(">>> PHASE 3: ELBOW METHOD - FINDING OPTIMAL NUMBER OF CLUSTERS")
print("-" * 65)

X = df[["AnnualIncome", "SpendingScore"]].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

wcss = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

# Find elbow: biggest drop starting from K=3 onwards
# (K=2 is often trivial; K=3+ gives more business value)
drops = [wcss[i] - wcss[i+1] for i in range(len(wcss)-1)]
optimal_k = drops[2:].index(max(drops[2:])) + 4  # search from index 2 (k=3->k=4)

print(f"  WCSS values per K:")
print(f"  {'K':>4} {'WCSS':>12}")
print(f"  {'-'*4} {'-'*12}")
for k, w in zip(K_range, wcss):
    marker = "  <-- OPTIMAL (Elbow)" if k == optimal_k else ""
    print(f"  {k:>4} {w:>12.2f}{marker}")

print()
print(f"  [RESULT] Optimal number of clusters K = {optimal_k}")

# ═══════════════════════════════════════════════════════════════
#  PHASE 4: APPLY K-MEANS CLUSTERING
# ═══════════════════════════════════════════════════════════════
print()
print(f">>> PHASE 4: APPLYING K-MEANS WITH K={optimal_k}")
print("-" * 65)

kmeans = KMeans(n_clusters=optimal_k, init="k-means++", n_init=10, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

print(f"  [OK] K-Means applied with K = {optimal_k}")
print(f"  [OK] Cluster labels assigned to all {len(df)} customers")

# Cluster summary
print()
print(f"  CLUSTER SUMMARY:")
print(f"  {'Cluster':>8} {'Size':>8} {'Avg Income':>12} {'Avg Score':>12} {'Avg Age':>10}")
print(f"  {'-'*8} {'-'*8} {'-'*12} {'-'*12} {'-'*10}")

cluster_summary = df.groupby("Cluster").agg(
    Size=("Cluster", "count"),
    AvgIncome=("AnnualIncome", "mean"),
    AvgScore=("SpendingScore", "mean"),
    AvgAge=("Age", "mean")
).round(1)

for idx, row in cluster_summary.iterrows():
    print(f"  {idx:>8} {int(row['Size']):>8} {row['AvgIncome']:>12.1f}"
          f" {row['AvgScore']:>12.1f} {row['AvgAge']:>10.1f}")

# Label clusters based on dataset median Income & Spending Score
inc_med   = df["AnnualIncome"].median()
score_med = df["SpendingScore"].median()
print()
print(f"  CLUSTER INTERPRETATION (thresholds: Income median={inc_med:.1f}k, Score median={score_med:.0f}):")
cluster_labels = {}
for idx, row in cluster_summary.iterrows():
    inc = row["AvgIncome"]
    score = row["AvgScore"]
    if inc >= inc_med and score >= score_med:
        label = "High Income, High Spender  (Premium)"
    elif inc >= inc_med and score < score_med:
        label = "High Income, Low Spender   (Saver)"
    elif inc < inc_med and score >= score_med:
        label = "Low Income, High Spender   (Impulsive)"
    elif inc < inc_med and score < score_med:
        label = "Low Income, Low Spender    (Budget)"
    else:
        label = "Mid Income, Mid Spender    (Average)"
    cluster_labels[idx] = label
    print(f"  Cluster {idx}: {label}")

# MAX and MIN clusters
largest_cluster  = cluster_summary["Size"].idxmax()
smallest_cluster = cluster_summary["Size"].idxmin()
print()
print(f"  Largest  Cluster [MAX]: Cluster {largest_cluster}"
      f" ({int(cluster_summary.loc[largest_cluster, 'Size'])} customers)")
print(f"  Smallest Cluster [MIN]: Cluster {smallest_cluster}"
      f" ({int(cluster_summary.loc[smallest_cluster, 'Size'])} customers)")

# ═══════════════════════════════════════════════════════════════
#  PHASE 5: VISUALIZATIONS (5 Charts)
# ═══════════════════════════════════════════════════════════════
print()
print(">>> PHASE 5: GENERATING VISUALIZATIONS (5 Charts)")
print("-" * 65)

plt.style.use("seaborn-v0_8-whitegrid")
CLUSTER_COLORS = ["#6C63FF", "#FF6584", "#43B97F", "#FFB347", "#56CCF2",
                  "#E74C3C", "#2ECC71"]
COLORS = ["#6C63FF", "#FF6584", "#43B97F", "#FFB347", "#56CCF2"]

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
fig.suptitle(
    "Task 6: Customer Segmentation (K-Means Clustering)\n"
    "Intern: Leena Chekuri  |  Synent Technologies",
    fontsize=13, fontweight="bold", y=0.97
)
fig.delaxes(axes[1, 2])   # Only 5 charts

# ── Chart 1: Elbow Curve ─────────────────────────────────────
ax1 = axes[0, 0]
ax1.plot(list(K_range), wcss, color=COLORS[0], linewidth=2.2,
         marker="o", markersize=6)
ax1.axvline(optimal_k, color=COLORS[1], linestyle="--",
            linewidth=1.8, label=f"Optimal K={optimal_k}")
ax1.scatter([optimal_k], [wcss[optimal_k-1]], color=COLORS[1],
            s=120, zorder=5)
ax1.annotate(f"Elbow\nK={optimal_k}",
             xy=(optimal_k, wcss[optimal_k-1]),
             xytext=(optimal_k + 1, wcss[optimal_k-1] + (wcss[0] - wcss[-1])*0.1),
             arrowprops=dict(arrowstyle="->", color=COLORS[1]),
             fontsize=8, color=COLORS[1], fontweight="bold")
ax1.set_title("Elbow Method (Optimal K)", fontweight="bold", fontsize=11)
ax1.set_xlabel("Number of Clusters (K)")
ax1.set_ylabel("WCSS")
ax1.legend(fontsize=9)
print(f"  [1/5] Elbow Curve              - DONE  | Optimal K = {optimal_k}")

# ── Chart 2: Customer Clusters Scatter ───────────────────────
ax2 = axes[0, 1]
for cluster_id in sorted(df["Cluster"].unique()):
    mask = df["Cluster"] == cluster_id
    ax2.scatter(
        df.loc[mask, "AnnualIncome"],
        df.loc[mask, "SpendingScore"],
        c=CLUSTER_COLORS[cluster_id],
        label=f"C{cluster_id}",
        s=60, alpha=0.85, edgecolors="white", linewidths=0.5
    )
# Plot centroids (inverse transform back to original scale)
centers_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax2.scatter(centers_orig[:, 0], centers_orig[:, 1],
            c="black", marker="X", s=180, zorder=6, label="Centroids")
ax2.set_title(f"Customer Clusters (K={optimal_k})", fontweight="bold", fontsize=11)
ax2.set_xlabel("Annual Income (k$)")
ax2.set_ylabel("Spending Score (1-100)")
ax2.legend(fontsize=8, ncol=2)
# Annotate max/min spending score
max_score_row = df.loc[df["SpendingScore"].idxmax()]
min_score_row = df.loc[df["SpendingScore"].idxmin()]
ax2.annotate(f"MAX Score: {int(max_score_row['SpendingScore'])}",
             xy=(max_score_row["AnnualIncome"], max_score_row["SpendingScore"]),
             xytext=(max_score_row["AnnualIncome"] - 25, max_score_row["SpendingScore"] - 10),
             arrowprops=dict(arrowstyle="->", color="red"),
             fontsize=7.5, color="red", fontweight="bold")
ax2.annotate(f"MIN Score: {int(min_score_row['SpendingScore'])}",
             xy=(min_score_row["AnnualIncome"], min_score_row["SpendingScore"]),
             xytext=(min_score_row["AnnualIncome"] + 8, min_score_row["SpendingScore"] + 8),
             arrowprops=dict(arrowstyle="->", color="gray"),
             fontsize=7.5, color="gray", fontweight="bold")
print(f"  [2/5] Cluster Scatter Plot     - DONE  |"
      f" MAX Score: {int(df['SpendingScore'].max())}, MIN Score: {int(df['SpendingScore'].min())}")

# ── Chart 3: Cluster Size Distribution ───────────────────────
ax3 = axes[0, 2]
sizes = cluster_summary["Size"].values
clabels = [f"Cluster {i}" for i in cluster_summary.index]
bars3 = ax3.bar(clabels, sizes,
                color=[CLUSTER_COLORS[i] for i in cluster_summary.index],
                edgecolor="white", linewidth=0.7)
ax3.set_title("Cluster Size Distribution", fontweight="bold", fontsize=11)
ax3.set_xlabel("Cluster")
ax3.set_ylabel("Number of Customers")
ax3.tick_params(axis="x", rotation=20)
for bar in bars3:
    h = bar.get_height()
    is_max = h == max(sizes)
    is_min = h == min(sizes)
    tag = "MAX" if is_max else ("MIN" if is_min else "")
    col = "red" if is_max else ("gray" if is_min else "black")
    ax3.text(bar.get_x() + bar.get_width()/2, h + 0.5,
             f"{tag}\n{int(h)}" if tag else str(int(h)),
             ha="center", fontsize=8, color=col, fontweight="bold" if tag else "normal")
print(f"  [3/5] Cluster Size Distribution - DONE |"
      f" MAX: Cluster {largest_cluster} ({int(cluster_summary.loc[largest_cluster, 'Size'])})")

# ── Chart 4: Avg Income & Spending per Cluster ───────────────
ax4 = axes[1, 0]
x4 = np.arange(len(cluster_summary))
w = 0.35
bars_inc  = ax4.bar(x4 - w/2, cluster_summary["AvgIncome"],  w,
                    label="Avg Income (k$)", color=COLORS[0], edgecolor="white")
bars_sco  = ax4.bar(x4 + w/2, cluster_summary["AvgScore"],   w,
                    label="Avg Spending Score", color=COLORS[1], edgecolor="white")
ax4.set_title("Avg Income vs Spending per Cluster", fontweight="bold", fontsize=11)
ax4.set_xlabel("Cluster")
ax4.set_ylabel("Value")
ax4.set_xticks(x4)
ax4.set_xticklabels([f"C{i}" for i in cluster_summary.index])
ax4.legend(fontsize=8)
# MAX/MIN labels on income bars
inc_vals = cluster_summary["AvgIncome"].values
for bar, val in zip(bars_inc, inc_vals):
    tag = "MAX" if val == max(inc_vals) else ("MIN" if val == min(inc_vals) else "")
    col = "red" if tag == "MAX" else ("gray" if tag == "MIN" else "black")
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{tag}" if tag else "", ha="center", fontsize=7, color=col, fontweight="bold")
print(f"  [4/5] Income vs Spending Chart - DONE")

# ── Chart 5: Age Distribution per Cluster ────────────────────
ax5 = axes[1, 1]
for cluster_id in sorted(df["Cluster"].unique()):
    ages = df[df["Cluster"] == cluster_id]["Age"]
    ax5.hist(ages, bins=12, alpha=0.6,
             color=CLUSTER_COLORS[cluster_id],
             label=f"C{cluster_id}", edgecolor="white", linewidth=0.4)
ax5.axvline(df["Age"].min(), color="gray",  linestyle="--", linewidth=1.2,
            label=f"Min Age: {int(df['Age'].min())}")
ax5.axvline(df["Age"].max(), color="red",   linestyle="--", linewidth=1.2,
            label=f"Max Age: {int(df['Age'].max())}")
ax5.set_title("Age Distribution per Cluster", fontweight="bold", fontsize=11)
ax5.set_xlabel("Age")
ax5.set_ylabel("Count")
ax5.legend(fontsize=7, ncol=2)
print(f"  [5/5] Age Distribution Chart   - DONE  |"
      f" Min Age: {int(df['Age'].min())}, Max Age: {int(df['Age'].max())}")

plt.tight_layout(rect=[0, 0, 1, 0.94])
out_png = os.path.join(OUTPUT_DIR, "task6_visualizations.png")
plt.savefig(out_png, dpi=150, bbox_inches="tight", facecolor="white")
plt.show()
print(f"\n  Visualization saved -> {out_png}")

# ═══════════════════════════════════════════════════════════════
#  PHASE 6: EXPORT SEGMENTED DATASET
# ═══════════════════════════════════════════════════════════════
print()
print(">>> PHASE 6: EXPORTING SEGMENTED DATASET")
print("-" * 65)
df["ClusterLabel"] = df["Cluster"].map(cluster_labels)
out_csv = os.path.join(OUTPUT_DIR, "customers_segmented.csv")
df.to_csv(out_csv, index=False)
print(f"  [SAVED] Segmented CSV -> {out_csv}")

# ═══════════════════════════════════════════════════════════════
#  FINAL SUMMARY REPORT
# ═══════════════════════════════════════════════════════════════
print()
print("=" * 65)
print("  TASK 6 - FINAL SUMMARY REPORT")
print("=" * 65)
print(f"  Intern             : Leena Chekuri")
print(f"  Organization       : Synent Technologies")
print(f"  Task               : Task 6 - Customer Segmentation")
print(f"  Dataset            : store_customers.csv (1000 store customers)")
print("-" * 65)
print(f"  Total Customers    : {len(df)}")
print(f"  Features Used      : AnnualIncome, SpendingScore")
print(f"  Algorithm          : K-Means Clustering (k-means++)")
print(f"  Optimal Clusters   : K = {optimal_k}  (Elbow Method)")
print("-" * 65)
print(f"  CLUSTER BREAKDOWN:")
for idx, row in cluster_summary.iterrows():
    tag = "[MAX]" if idx == largest_cluster else ("[MIN]" if idx == smallest_cluster else "     ")
    print(f"  Cluster {idx} {tag}: {int(row['Size']):>3} customers | "
          f"Income: {row['AvgIncome']:.0f}k | Score: {row['AvgScore']:.0f} | "
          f"Age: {row['AvgAge']:.0f}")
print("-" * 65)
print(f"  KEY INSIGHTS:")
print(f"  1. Optimal K = {optimal_k} clusters identified via Elbow Method")
print(f"  2. Largest  cluster [MAX]: Cluster {largest_cluster}"
      f" ({int(cluster_summary.loc[largest_cluster, 'Size'])} customers)")
print(f"  3. Smallest cluster [MIN]: Cluster {smallest_cluster}"
      f" ({int(cluster_summary.loc[smallest_cluster, 'Size'])} customers)")
print(f"  4. Max Annual Income [MAX]: k${df['AnnualIncome'].max()}")
print(f"     Min Annual Income [MIN]: k${df['AnnualIncome'].min()}")
print(f"  5. Max Spending Score [MAX]: {int(df['SpendingScore'].max())}")
print(f"     Min Spending Score [MIN]: {int(df['SpendingScore'].min())}")
print(f"  6. Age range: {int(df['Age'].min())} - {int(df['Age'].max())} years")
print("-" * 65)
print(f"  OUTPUT FILES:")
print(f"  - outputs/customers_segmented.csv")
print(f"  - outputs/task6_visualizations.png")
print("=" * 65)
print()
print("  [DONE] Task 6 Complete! Customer segments are ready.")
print("  [DONE] All 3 Required Tasks Completed!")
print()
