"""Row-normalized confusion matrices of one run: test repositories and gold set, side by side.

python src/visualization/confusion.py [--run tfidf_text_clean]
    ->  docs/visuals/confusion_<run>.png / .pdf
"""

import argparse

import pandas as pd
import matplotlib.pyplot as plt

from common import BEST_RUN, GOLD, GOLD_REFERENCE, RESULTS, RUNS, plot_confusion, require, save


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=BEST_RUN, choices=list(RUNS))
    args = ap.parse_args(argv)

    test_cm = pd.read_csv(require(RESULTS / args.run / "confusion.csv"), index_col=0)

    pred = pd.read_csv(require(GOLD / "predictions.csv"), dtype=str)
    if args.run not in pred.columns:
        raise SystemExit(f"{args.run} has no gold predictions; run src/gold/evaluate_gold.py first.")
    ref = pred[GOLD_REFERENCE]
    keep = ref.notna() & ref.ne("unclear")
    gold_cm = pd.crosstab(ref[keep], pred.loc[keep, args.run])

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), constrained_layout=True)
    plot_confusion(axes[0], test_cm, "Test repositories (maintainer labels)",
                   "Predicted class", "True class (issues)")
    im = plot_confusion(axes[1], gold_cm, "Gold set (gold labels)",
                        "Predicted class", "True class (issues)")
    fig.colorbar(im, ax=axes, fraction=0.025, label="Share of the true class")
    fig.suptitle(f"Confusion matrices: {RUNS[args.run]} (cells in %)")
    save(fig, f"confusion_{args.run}")


if __name__ == "__main__":
    main()