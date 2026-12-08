"""Per-class F1 of every run: test repositories and gold set as two heatmaps.

python src/visualization/per_class_f1.py   ->  docs/visuals/per_class_f1.png / .pdf
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import CLASSES, GOLD, RESULTS, RUNS, available_runs, require, save


def load_table(paths):
    """class x run table of F1, plus the support column of the first file."""
    f1, support = {}, None
    for run, path in paths.items():
        df = pd.read_csv(path).set_index("class")
        f1[run] = df["f1"]
        if support is None:
            support = df["support"]
    return pd.DataFrame(f1).reindex(CLASSES), support.reindex(CLASSES).fillna(0)


def heatmap(ax, table, support, title):
    data = table.to_numpy(dtype=float)
    im = ax.imshow(data, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [RUNS[r].replace(" (", "\n(") for r in table.columns],
                  rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), [f"{c} ({int(n)})" for c, n in support.items()])
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if data[i, j] > 0.6 else "black")
    ax.set_title(title)
    return im


def main():
    runs = available_runs()
    test_paths = {r: require(RESULTS / r / "per_class.csv") for r in runs}
    gold_paths = {r: GOLD / f"per_class_{r}.csv" for r in runs if (GOLD / f"per_class_{r}.csv").exists()}
    if not gold_paths:
        raise SystemExit("No gold per-class files; run src/gold/evaluate_gold.py first.")

    test_f1, test_n = load_table(test_paths)
    gold_f1, gold_n = load_table(gold_paths)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), constrained_layout=True)
    heatmap(axes[0], test_f1, test_n, "Test repositories (maintainer labels)")
    im = heatmap(axes[1], gold_f1, gold_n, "Gold set (gold labels)")
    axes[0].set_ylabel("Class (issues)")
    fig.colorbar(im, ax=axes, fraction=0.02, label="F1")
    fig.suptitle("Per-class F1 by run")
    save(fig, "per_class_f1")


if __name__ == "__main__":
    main()