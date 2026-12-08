"""How maintainer labels compare with the gold labels on the 150 gold issues.

python src/visualization/label_agreement.py   ->  docs/visuals/label_agreement.png / .pdf
Needs data/results/gold/ from src/gold/evaluate_gold.py.
"""

import json

import pandas as pd
import matplotlib.pyplot as plt

from common import GOLD, GOLD_REFERENCE, plot_confusion, require, save


def main():
    pair = f"maintainer_vs_{GOLD_REFERENCE}"
    cm = pd.read_csv(require(GOLD / f"agreement_{pair}.csv"), index_col=0)
    stats = json.loads(require(GOLD / "agreement.json").read_text())["pairs"][pair]

    fig, ax = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    im = plot_confusion(ax, cm,
                        f"Maintainer vs gold labels (n = {stats['n']}, "
                        f"agreement {stats['accuracy']:.1%}, κ = {stats['kappa']:.2f})",
                        "Gold label", "Maintainer label, mapped (issues)")
    fig.colorbar(im, ax=ax, fraction=0.04, label="Share of the maintainer class")
    save(fig, "label_agreement")


if __name__ == "__main__":
    main()