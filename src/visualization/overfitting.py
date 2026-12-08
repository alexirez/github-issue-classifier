"""Overfitting check: train, validation, test and gold macro-F1 of every run.

python src/visualization/overfitting.py   ->  docs/visuals/overfitting.png / .pdf
Needs data/results/overfit_check.csv from src/training/score_splits.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import GOLD_COLOR, RESULTS, RUNS, require, save

SPLITS = [
    ("train_macro_f1", "Train (in-sample)", "#3b3b3b"),
    ("val_macro_f1", "Validation", "#8a8a8a"),
    ("test_macro_f1", "Test", "#c4c4c4"),
    ("gold_macro_f1", "Gold set", GOLD_COLOR),
]


def main():
    df = pd.read_csv(require(RESULTS / "overfit_check.csv")).set_index("run")
    runs = [r for r in RUNS if r in df.index]
    runs.sort(key=lambda r: -df.loc[r, "train_minus_test"])

    x = np.arange(len(runs))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, (col, label, color) in enumerate(SPLITS):
        ax.bar(x + (k - 1.5) * w, df.loc[runs, col], w, label=label, color=color)
    for i, r in enumerate(runs):
        ax.text(i, df.loc[r, "train_macro_f1"] + 0.03, f"train − test: {df.loc[r, 'train_minus_test']:.2f}",
                ha="center", fontsize=8)

    ax.set_xticks(x, [RUNS[r].replace(" (", "\n(") for r in runs], fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Macro-F1")
    ax.set_title("Fit on training repositories vs unseen data (all runs fit on train only)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    save(fig, "overfitting")


if __name__ == "__main__":
    main()