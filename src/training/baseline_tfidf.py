"""TF-IDF + logistic regression baseline (the floor for the MiniLM comparison).

python src/training/baseline_tfidf.py [--text-field text_clean] [--boot 1000] [--seed 42]

Reads   data/processed/cleaned_issues.jsonl
Writes  data/results/tfidf_<text-field>/
          results.json         (chosen C, val scores, test macro-F1, bootstrap 95% CI, versions)
          per_class.csv        (precision / recall / F1 / support per class)
          confusion.csv        (rows = true class, columns = predicted class)
          predictions.csv      (test predictions, reused for the paired bootstrap vs MiniLM)

Protocol (matches the methods report):
  - fit on train repos only for each C in {0.1, 1, 10}; pick C by validation macro-F1
  - refit on train + val with the chosen C; score the test repos ONCE
  - bootstrap over test repositories (not issues) for the 95% interval
Run with --text-field text_raw for the cleaning ablation (A1).
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "processed" / "cleaned_issues.jsonl"
C_GRID = (0.1, 1, 10)

def log_time(run, seconds, note=""):
    """Append one line to data/training_times.txt (shared by every method for the cost comparison)."""
    path = ROOT / "data" / "training_times.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now():%Y-%m-%d %H:%M}\t{run}\t{seconds:.0f}s ({seconds / 60:.1f} min)\t{note}\n")


# ---------------------------------------------------------------------------
# Shared evaluation helpers (the MiniLM script should import these)
# ---------------------------------------------------------------------------
def macro_f1_from_cm(cm):
    """Macro-F1 from a confusion matrix; classes with no true examples are excluded."""
    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    denom = support + cm.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return f1[support > 0].mean()


def repo_confusions(test_df, y_pred, classes):
    """One confusion matrix per test repo -> array (n_repos, K, K), repos in sorted order."""
    k = {c: i for i, c in enumerate(classes)}
    repos = sorted(test_df["repo"].unique())
    r_idx = {r: i for i, r in enumerate(repos)}
    cms = np.zeros((len(repos), len(classes), len(classes)), dtype=np.int64)
    for repo, t, p in zip(test_df["repo"], test_df["class"], y_pred):
        cms[r_idx[repo], k[t], k[p]] += 1
    return cms


def boot_indices(n_repos, n_boot, seed):
    """Resampled repo indices. Reuse the same seed for every method -> paired bootstrap."""
    return np.random.default_rng(seed).integers(0, n_repos, size=(n_boot, n_repos))


def bootstrap_macro_f1(cms, idx):
    return np.array([macro_f1_from_cm(cms[i].sum(axis=0)) for i in idx])


# ---------------------------------------------------------------------------
def make_model(C):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=3),
        LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=1000),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-field", default="text_clean",
                    choices=["text_raw", "text_clean", "text_notemplate"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42, help="bootstrap seed")
    args = ap.parse_args()

    df = pd.read_json(DATA, lines=True)
    train, val, test = (df[df["split"] == s] for s in ("train", "val", "test"))
    classes = sorted(df["class"].unique())
    f = args.text_field
    print(f"text field: {f} | train {len(train)}, val {len(val)}, test {len(test)}")
    t_start = time.time()

    # 1) choose C on validation macro-F1 (train-only fit)
    val_scores = {}
    for C in C_GRID:
        model = make_model(C).fit(train[f], train["class"])
        val_scores[C] = f1_score(val["class"], model.predict(val[f]), average="macro", labels=classes)
        print(f"  C={C:<5} val macro-F1 = {val_scores[C]:.4f}")
    best_C = max(val_scores, key=val_scores.get)
    print(f"chosen C = {best_C}")

    # 2) refit on train + val, score test once
    trval = pd.concat([train, val])
    model = make_model(best_C).fit(trval[f], trval["class"])
    y_pred = model.predict(test[f])
    y_true = test["class"].to_numpy()
    log_time(f"tfidf_{f}", time.time() - t_start, f"chosen C={best_C}, covers C grid + refit + test prediction")

    macro = f1_score(y_true, y_pred, average="macro", labels=classes)
    single = test["matched_classes"].map(len).to_numpy() == 1
    macro_single = f1_score(y_true[single], y_pred[single], average="macro", labels=classes)
    majority = trval["class"].mode()[0]
    macro_majority = f1_score(y_true, [majority] * len(y_true), average="macro", labels=classes)

    # 3) bootstrap over test repositories
    cms = repo_confusions(test, y_pred, classes)
    scores = bootstrap_macro_f1(cms, boot_indices(len(cms), args.boot, args.seed))
    lo, hi = np.percentile(scores, [2.5, 97.5])

    # 4) save everything
    out = ROOT / "data" / "results" / f"tfidf_{f}"
    out.mkdir(parents=True, exist_ok=True)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f1, "support": sup}
                 ).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes), index=classes, columns=classes
                 ).to_csv(out / "confusion.csv")
    pd.DataFrame({"repo": test["repo"], "number": test["number"], "y_true": y_true, "y_pred": y_pred}
                 ).to_csv(out / "predictions.csv", index=False)
    results = {
        "method": "tfidf_lr", "text_field": f, "chosen_C": best_C,
        "val_macro_f1": {str(k): v for k, v in val_scores.items()},
        "test_macro_f1": macro, "test_macro_f1_single_match_only": macro_single,
        "test_accuracy": accuracy_score(y_true, y_pred),
        "majority_class_macro_f1": macro_majority,
        "bootstrap": {"B": args.boot, "seed": args.seed, "ci95": [lo, hi]},
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\nTEST macro-F1 = {macro:.4f}  (95% CI {lo:.4f} to {hi:.4f})")
    print(f"majority-class macro-F1 = {macro_majority:.4f} | single-match-only = {macro_single:.4f}")
    print(pd.read_csv(out / "per_class.csv").round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()