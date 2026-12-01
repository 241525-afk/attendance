
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV_PATH = os.path.join(
    ROOT, "reports", "fusion_trials.csv"
)

OUT_DIR = os.path.join(
    ROOT, "reports", "fusion_plots"
)

os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

required = [
    "condition",
    "label",
    "single_avg",
    "single_bestq",
    "mean_fused",
    "qw_fused"
]

for col in required:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

methods = [
    "single_avg",
    "single_bestq",
    "mean_fused",
    "qw_fused"
]

df[methods] = df[methods].apply(
    pd.to_numeric, errors="coerce"
)

print("=" * 55)
print("PHASE 12 - FUSION ANALYSIS")
print("=" * 55)

print("\nTrial counts:")
print(df.groupby(["label", "condition"]).size())

# Genuine trials only
genuine = df[df["label"] == "genuine"].copy()

if genuine.empty:
    raise ValueError("No genuine trials found.")

# Summary by condition
summary = genuine.groupby("condition")[methods].mean()

print("\nMean similarity scores:")
print(summary.round(4))

summary.to_csv(
    os.path.join(OUT_DIR, "condition_summary.csv")
)

# Plot 1: Condition-wise comparison
ax = summary.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8
)

ax.set_title("Fusion Methods - Condition-wise Comparison")
ax.set_xlabel("Condition")
ax.set_ylabel("Mean Cosine Similarity")
ax.grid(axis="y", alpha=0.3)
ax.legend(title="Method")

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "condition_comparison.png"),
    dpi=150
)
plt.close()

# Plot 2: Overall method comparison
overall = genuine[methods].mean()

plt.figure(figsize=(9, 5))

overall.plot(
    kind="bar",
    color=["steelblue", "orange", "seagreen", "purple"]
)

plt.title("Overall Genuine Similarity Comparison")
plt.ylabel("Mean Cosine Similarity")
plt.xlabel("Method")
plt.grid(axis="y", alpha=0.3)

plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "overall_comparison.png"),
    dpi=150
)
plt.close()

# Plot 3: Score distributions
plt.figure(figsize=(10, 6))

for method in methods:
    values = genuine[method].dropna()

    plt.hist(
        values,
        bins=20,
        alpha=0.4,
        label=method
    )

plt.title("Genuine Similarity Score Distributions")
plt.xlabel("Cosine Similarity")
plt.ylabel("Frequency")
plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    os.path.join(OUT_DIR, "score_distributions.png"),
    dpi=150
)
plt.close()

print("\nSaved analysis files:")
print(OUT_DIR)

print("\nGenerated:")
print("1. condition_summary.csv")
print("2. condition_comparison.png")
print("3. overall_comparison.png")
print("4. score_distributions.png")

print("\nPHASE 12 VISUALIZATION COMPLETED")
