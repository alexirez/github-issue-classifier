"""Frozen MiniLM embeddings + logistic regression (the method tested against TF-IDF).

python src/training/minilm_lr.py [--text-field text_clean] [--boot 1000] [--seed 42]

Reads   data/processed/cleaned_issues.jsonl
        data/results/tfidf_<text-field>/predictions.csv   (for the paired comparison)
Writes  data/cache/minilm_<text-field>.npz                (cached embeddings, git-ignored)
        data/results/minilm_<text-field>/                 (same files as the TF-IDF run)

Only the features change versus baseline_tfidf.py: the classifier (L-BFGS logistic regression,
balanced class weights), C grid, split, text and bootstrap seed are identical. The encoder is
frozen: all-MiniLM-L6-v2, 384-d, text truncated to 256 word pieces, mean pooling, L2-normalized.
Run baseline_tfidf.py with the same --text-field first so the paired bootstrap can run.
"""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from baseline_tfidf import (C_GRID, DATA, ROOT, boot_indices, bootstrap_macro_f1,
                            macro_f1_from_cm, repo_confusions)

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ = 256
H1_MARGIN = 0.03


def get_embeddings(texts, field):
    """Encode once, then reuse from disk. The cache is invalidated if the texts change."""
    cache_dir = ROOT / "data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"minilm_{field}.npz"
    digest = hashlib.sha256("\x1f".join(texts).encode("utf-8")).hexdigest()
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["digest"]) == digest:
            print(f"loaded cached embeddings: {path.name}")
            return z["emb"], "cache"

    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"encoding {len(texts)} texts on {device} ...")
    encoder = SentenceTransformer(MODEL, device=device)
    encoder.max_seq_length = MAX_SEQ
    emb = encoder.encode(texts, batch_size=64, normalize_embeddings=True,
                         show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
    np.savez(path, emb=emb, digest=np.array(digest))
    return emb, device


def make_model(C):
    return LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-field", default="text_clean",
                    choices=["text_raw", "text_clean", "text_notemplate"])
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42, help="bootstrap seed (same as the TF-IDF run)")
    args = ap.parse_args()
    f = args.text_field

    df = pd.read_json(DATA, lines=True).reset_index(drop=True)
    X, device = get_embeddings(df[f].tolist(), f)
    is_ = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "test")}
    train, val, test = (df[is_[s]] for s in ("train", "val", "test"))
    classes = sorted(df["class"].unique())
    print(f"text field: {f} | train {len(train)}, val {len(val)}, test {len(test)}")

    # 1) choose C on validation macro-F1 (train-only fit)
    val_scores = {}
    for C in C_GRID:
        clf = make_model(C).fit(X[is_["train"]], train["class"])
        val_scores[C] = f1_score(val["class"], clf.predict(X[is_["val"]]), average="macro", labels=classes)
        print(f"  C={C:<5} val macro-F1 = {val_scores[C]:.4f}")
    best_C = max(val_scores, key=val_scores.get)
    print(f"chosen C = {best_C}")

    # 2) refit on train + val, score test once
    tv = is_["train"] | is_["val"]
    clf = make_model(best_C).fit(X[tv], df.loc[tv, "class"])
    y_pred = clf.predict(X[is_["test"]])
    y_true = test["class"].to_numpy()
    macro = f1_score(y_true, y_pred, average="macro", labels=classes)
    single = test["matched_classes"].map(len).to_numpy() == 1
    macro_single = f1_score(y_true[single], y_pred[single], average="macro", labels=classes)

    # 3) bootstrap over test repositories
    cms = repo_confusions(test, y_pred, classes)
    idx = boot_indices(len(cms), args.boot, args.seed)
    scores = bootstrap_macro_f1(cms, idx)
    lo, hi = np.percentile(scores, [2.5, 97.5])

    # 4) paired comparison with the TF-IDF baseline (same repos resampled in each draw)
    paired = None
    tf_path = ROOT / "data" / "results" / f"tfidf_{f}" / "predictions.csv"
    if tf_path.exists():
        tf = pd.read_csv(tf_path).set_index(["repo", "number"])["y_pred"]
        y_tf = tf.reindex(pd.MultiIndex.from_arrays([test["repo"], test["number"]])).to_numpy()
        if pd.isna(y_tf).any():
            raise SystemExit("TF-IDF predictions do not cover the same test issues. Re-run baseline_tfidf.py.")
        cms_tf = repo_confusions(test, y_tf, classes)
        tf_macro = macro_f1_from_cm(cms_tf.sum(axis=0))
        diff = scores - bootstrap_macro_f1(cms_tf, idx)
        d = macro - tf_macro
        dlo, dhi = np.percentile(diff, [2.5, 97.5])
        paired = {"tfidf_macro_f1": tf_macro, "diff": d, "diff_ci95": [dlo, dhi],
                  "share_of_draws_diff_le_0": float((diff <= 0).mean()),
                  "H1_supported": bool(d >= H1_MARGIN and dlo > 0)}
    else:
        print(f"NOTE: {tf_path} not found; skipping the paired comparison.")

    # 5) save everything
    out = ROOT / "data" / "results" / f"minilm_{f}"
    out.mkdir(parents=True, exist_ok=True)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f1, "support": sup}
                 ).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes), index=classes, columns=classes
                 ).to_csv(out / "confusion.csv")
    pd.DataFrame({"repo": test["repo"], "number": test["number"], "y_true": y_true, "y_pred": y_pred}
                 ).to_csv(out / "predictions.csv", index=False)
    results = {
        "method": "minilm_lr", "encoder": MODEL, "max_seq_length": MAX_SEQ, "encoded_on": device,
        "text_field": f, "chosen_C": best_C,
        "val_macro_f1": {str(k): v for k, v in val_scores.items()},
        "test_macro_f1": macro, "test_macro_f1_single_match_only": macro_single,
        "test_accuracy": accuracy_score(y_true, y_pred),
        "bootstrap": {"B": args.boot, "seed": args.seed, "ci95": [lo, hi]},
        "paired_vs_tfidf": paired,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\nTEST macro-F1 = {macro:.4f}  (95% CI {lo:.4f} to {hi:.4f}) | single-match-only = {macro_single:.4f}")
    if paired:
        print(f"TF-IDF macro-F1 = {paired['tfidf_macro_f1']:.4f} | difference = {paired['diff']:+.4f} "
              f"(95% CI {paired['diff_ci95'][0]:+.4f} to {paired['diff_ci95'][1]:+.4f})")
        print(f"H1 (diff >= {H1_MARGIN} and CI excludes 0): {'SUPPORTED' if paired['H1_supported'] else 'NOT supported'}")
    print(pd.read_csv(out / "per_class.csv").round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()