"""Macro-F1 of every run on the test repositories and on the gold set, with 95% intervals.

python src/visualization/macro_f1_compared.py   ->  docs/visuals/macro_f1_compared.png / .pdf
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import (GOLD, GOLD_COLOR, GOLD_REFERENCE, RUNS, TEST_COLOR, available_runs,
                    load_results, require, save)


def main():
    summary = pd.read_csv(require(GOLD / "summary.csv"))
    gold = summary[summary["reference"] == GOLD_REFERENCE].set_index("run")
    runs = [r for r in available_runs() if r in gold.index]
    runs.sort(key=lambda r: gold.loc[r, "macro_f1"])  # best ends up at the top
    res = {r: load_results(r) for r in runs}

    test_val = np.array([res[r]["test_macro_f1"] for r in runs])
    test_ci = np.array([res[r]["bootstrap"]["ci95"] for r in runs])
    gold_val = gold.loc[runs, "macro_f1"].to_numpy()
    gold_ci = gold.loc[runs, ["ci_lo", "ci_hi"]].to_numpy()

    y = np.arange(len(runs))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * len(runs) + 1.6))
    for offset, vals, ci, color, label in [
        (h / 2, test_val, test_ci, TEST_COLOR, "Test repositories (maintainer labels)"),
        (-h / 2, gold_val, gold_ci, GOLD_COLOR, "Gold set (gold labels)"),
    ]:
        err = np.vstack([vals - ci[:, 0], ci[:, 1] - vals])
        ax.barh(y + offset, vals, h, xerr=err, color=color, label=label,
                error_kw={"capsize": 3, "elinewidth": 1})
        for yi, v, hi in zip(y + offset, vals, ci[:, 1]):
            ax.text(hi + 0.01, yi, f"{v:.3f}", va="center", fontsize=8)

    majority = res.get("tfidf_text_clean", {}).get("majority_class_macro_f1")
    if majority is not None:
        ax.axvline(majority, color="gray", linestyle=":", linewidth=1,
                   label=f"Majority class, test ({majority:.3f})")

    ax.set_yticks(y, [RUNS[r] for r in runs])
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Macro-F1 (95% bootstrap interval over repositories)")
    ax.set_title("Macro-F1 on unseen repositories")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    save(fig, "macro_f1_compared")


if __name__ == "__main__":
    main()