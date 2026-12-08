"""Issues per class in the train, validation and test repositories.

python src/visualization/class_distribution.py   ->  docs/visuals/class_distribution.png / .pdf
Needs data/analysis/class_counts_split.csv from src/training/split_data.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import ANALYSIS, CLASSES, require, save

SPLITS = [("train_issues", "Train", "#4c78a8"), ("val_issues", "Validation", "#f58518"),
          ("test_issues", "Test", "#54a24b")]


def main():
    df = pd.read_csv(require(ANALYSIS / "class_counts_split.csv"))
    df = df[df["class"] != "TOTAL"].set_index("class").reindex(CLASSES[::-1])
    total = df["issues"].sum()

    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    left = np.zeros(len(df))
    for col, label, color in SPLITS:
        ax.barh(y, df[col], left=left, color=color, label=label)
        left += df[col].to_numpy()
    for yi, n in zip(y, df["issues"]):
        ax.text(n + total * 0.005, yi, f"{n:,} ({n / total:.1%})", va="center", fontsize=8)

    ax.set_yticks(y, df.index)
    ax.set_xlim(0, df["issues"].max() * 1.18)
    ax.set_xlabel("Issues")
    ax.set_title(f"Issues per class and split ({total:,} issues, 99 repositories)")
    ax.legend(loc="lower right")
    save(fig, "class_distribution")


if __name__ == "__main__":
    main()