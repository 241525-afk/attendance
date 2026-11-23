
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

sys.path.insert(0, ROOT)

from app.quality import score_parts, combine, MIN_QUALITY


# ============================================
# 1. LOAD CSV
# ============================================

CSV_PATH = os.path.join(
    ROOT, "reports", "quality_frames.csv"
)

df = pd.read_csv(CSV_PATH)

print(
    f"{len(df)} frames, conditions: "
    f"{df['condition'].value_counts().to_dict()}"
)


# ============================================
# 2. RECOMPUTE QUALITY
# ============================================

quals = []

for r in df.itertuples():

    parts = score_parts({
        "blur": r.blur_raw,
        "light": r.light_raw,
        "width": r.width_raw,
        "offset": r.offset_raw
    })

    quals.append(combine(parts))

df["quality"] = quals


# ============================================
# 3. CONDITION ANALYSIS
# ============================================

print("\nMean raw values and quality per condition:")

print(
    df.groupby("condition")[
        [
            "blur_raw",
            "light_raw",
            "width_raw",
            "offset_raw",
            "quality",
            "genuine_score"
        ]
    ].mean().round(3)
)


below = (
    df["quality"] < MIN_QUALITY
).mean() * 100

print(
    f"\nFrames below MIN_QUALITY "
    f"({MIN_QUALITY}): {below:.1f}%"
)


# ============================================
# 4. QUALITY HISTOGRAM
# ============================================

plt.figure(figsize=(6, 4))

plt.hist(
    df["quality"],
    bins=20,
    color="steelblue",
    edgecolor="white"
)

plt.axvline(
    MIN_QUALITY,
    color="red",
    linestyle="--",
    label=f"MIN_QUALITY {MIN_QUALITY}"
)

plt.xlabel("Quality score")
plt.ylabel("Number of frames")
plt.title("Quality score distribution")

plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(
        ROOT, "reports", "quality_hist.png"
    ),
    dpi=150
)


# ============================================
# 5. QUALITY VS GENUINE SCORE
# ============================================

valid = df.dropna(
    subset=["genuine_score"]
)

if len(valid) > 2:

    plt.figure(figsize=(6, 4.5))

    for cond, g in valid.groupby("condition"):

        plt.scatter(
            g["quality"],
            g["genuine_score"],
            s=14,
            alpha=0.7,
            label=cond
        )

    slope, intercept = np.polyfit(
        valid["quality"],
        valid["genuine_score"],
        1
    )

    xs = np.linspace(
        valid["quality"].min(),
        valid["quality"].max(),
        50
    )

    plt.plot(
        xs,
        slope * xs + intercept,
        color="black",
        linewidth=1.5,
        label="linear fit"
    )

    r = np.corrcoef(
        valid["quality"],
        valid["genuine_score"]
    )[0, 1]

    plt.xlabel("Quality score")
    plt.ylabel("Genuine cosine score")

    plt.title(
        f"Quality vs genuine score (Pearson r = {r:.2f})"
    )

    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            ROOT, "reports", "quality_vs_score.png"
        ),
        dpi=150
    )

    print(
        f"\nPearson correlation: {r:.3f}"
    )

else:

    print(
        "\nNo genuine scores available. "
        "Scatter plot skipped."
    )


# ============================================
# 6. DISPLAY GRAPHS
# ============================================

plt.show()

print("\nQuality analysis completed!")
