"""Shared settings for the figures: paths, run names, colors, class order and saving.

Every figure script in this folder reads result files under data/results/ (and data/analysis/)
and writes a PNG (300 dpi, for the README and RESULTS.md) and a PDF (vector, for the report)
to docs/visuals/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "results"
GOLD = RESULTS / "gold"
ANALYSIS = ROOT / "data" / "analysis"
OUT = ROOT / "docs" / "visuals"

# run folder -> label shown in the figures, in a fixed order
RUNS = {
    "tfidf_text_clean": "TF-IDF + LR (clean)",
    "tfidf_text_raw": "TF-IDF + LR (raw)",
    "minilm_text_clean": "Frozen MiniLM + LR (clean)",
    "minilm_text_raw": "Frozen MiniLM + LR (raw)",
    "ft_all-MiniLM-L6-v2_text_clean": "Fine-tuned MiniLM (clean)",
    "ft_ModernBERT-base_text_clean": "Fine-tuned ModernBERT (clean)",
}

# classes from most to least frequent in the filtered data
CLASSES = ["bug", "feature", "documentation", "question", "maintenance",
           "security", "performance", "other", "dependency"]

BEST_RUN = "tfidf_text_clean"
GOLD_REFERENCE = "human"  # label source used for gold-set scores (labels_human.csv)

TEST_COLOR = "#4c78a8"
GOLD_COLOR = "#e45756"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def require(path):
    """Stop with a clear message if an input file is missing."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run the training and evaluation scripts first "
                         "(see docs/RESULTS.md, Reproduce).")
    return path


def available_runs():
    return [r for r in RUNS if (RESULTS / r / "results.json").exists()]


def load_results(run):
    return json.loads(require(RESULTS / run / "results.json").read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote docs/visuals/{name}.png and .pdf")


def plot_confusion(ax, cm, title, xlabel, ylabel):
    """Row-normalized confusion heatmap. Cells show the % of each row's issues; rows list their count."""
    cm = cm.reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    totals = cm.sum(axis=1)
    share = cm.div(totals.where(totals > 0, 1), axis=0)
    im = ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), [f"{c} ({n})" for c, n in totals.items()])
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            v = share.iat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return im