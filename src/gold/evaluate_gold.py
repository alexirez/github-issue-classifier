"""Scores every trained model on the hand-labeled gold set, and checks label agreement.

python src/gold/evaluate_gold.py [--reference human] [--baseline tfidf_text_clean] [--boot 1000] [--seed 42]

Reads   data/gold/gold_sample.jsonl          (gold issues + maintainer class; fine to open now)
        data/gold/labels_*.csv               (one file per annotator; only id and label are used)
        data/processed/cleaned_issues.jsonl  (to refit TF-IDF / MiniLM + LR on train + val)
        data/results/<run>/results.json      (chosen C, encoder, text field of each run)
        data/models/<run>/best.pt            (fine-tuned weights)
Writes  data/results/gold/
          agreement.json             (accuracy + Cohen's kappa for every pair of label sources,
                                      unclear counts, median seconds per issue)
          agreement_<a>_vs_<b>.csv   (confusion table, rows = a, columns = b)
          summary.csv                (run x reference: n, accuracy, macro-F1, 95% CI, paired diff)
          per_class_<run>.csv        (precision / recall / F1 vs --reference)
          predictions.csv            (gold id, every label source, every run's prediction)

TF-IDF and frozen-MiniLM runs store no fitted model, so they are refit on train + val with the C
chosen in their results.json. L-BFGS is deterministic, so this is the model scored on the test
repos. Fine-tuned runs load their best-validation checkpoint (no refit).
`unclear` is excluded per reference. Intervals bootstrap over gold repositories (same draws for
every run, so differences are paired). Macro-F1 averages over classes present in the reference.
"""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "training"))
sys.path.insert(0, str(ROOT / "src" / "cleaning"))
import baseline_tfidf as tfidf  # noqa: E402
from clean_issues import clean_parts, join, normalize  # noqa: E402

GOLD = ROOT / "data" / "gold"
RESULTS = ROOT / "data" / "results"
OUT = RESULTS / "gold"
METHODS = ("tfidf_lr", "minilm_lr", "finetuned_encoder")
TEXT_FIELDS = ("text_raw", "text_clean")


# ---------------------------------------------------------------------------
# Gold data and label sources
# ---------------------------------------------------------------------------
def load_gold():
    gold = pd.read_json(GOLD / "gold_sample.jsonl", lines=True).rename(columns={"class": "maintainer"})
    gold["title"] = gold["title"].fillna("")
    gold["body"] = gold["body"].fillna("")
    sources, annotators, times = ["maintainer"], [], {}
    for path in sorted(GOLD.glob("labels_*.csv")):
        name = path.stem.removeprefix("labels_")
        lab = pd.read_csv(path, dtype={"id": str, "label": str})
        if "seconds" in lab.columns:
            times[name] = float(pd.to_numeric(lab["seconds"], errors="coerce").median())
        gold = gold.merge(lab[["id", "label"]].rename(columns={"label": name}), on="id", how="left")
        missing = int(gold[name].isna().sum())
        if missing:
            print(f"WARNING: {path.name} has no label for {missing} of {len(gold)} gold issues")
        sources.append(name)
        annotators.append(name)

    # consensus: issues where every annotator gave the same (non-unclear) label
    if len(annotators) >= 2:
        a = gold[annotators]
        agree = a.notna().all(axis=1) & a.nunique(axis=1).eq(1) & a.iloc[:, 0].ne("unclear")
        gold["consensus"] = a.iloc[:, 0].where(agree)
        sources.append("consensus")

    # same text construction as src/cleaning/clean_issues.py
    raw, clean = [], []
    for t, b in zip(gold["title"], gold["body"]):
        raw.append(join(normalize(t), normalize(b)))
        ct, cb = clean_parts(t, b)
        clean.append(join(ct, cb))
    gold["text_raw"], gold["text_clean"] = raw, clean
    return gold, sources, annotators, times


def agreement(gold, sources, times):
    report = {"pairs": {}, "unclear": {}, "median_seconds_per_issue": times}
    for a, b in combinations(sources, 2):
        m = gold[a].notna() & gold[b].notna() & gold[a].ne("unclear") & gold[b].ne("unclear")
        ya, yb = gold.loc[m, a], gold.loc[m, b]
        if m.sum() == 0:
            continue
        report["pairs"][f"{a}_vs_{b}"] = {"n": int(m.sum()), "accuracy": accuracy_score(ya, yb),
                                          "kappa": cohen_kappa_score(ya, yb)}
        labels = sorted(set(ya) | set(yb))
        pd.DataFrame(confusion_matrix(ya, yb, labels=labels), index=labels, columns=labels
                     ).to_csv(OUT / f"agreement_{a}_vs_{b}.csv")
    for s in sources:
        report["unclear"][s] = int((gold[s] == "unclear").sum())
    return report


# ---------------------------------------------------------------------------
# Runs and predictions
# ---------------------------------------------------------------------------
def find_runs():
    runs = []
    for p in sorted(RESULTS.glob("*/results.json")):
        if p.parent == OUT:
            continue
        res = json.loads(p.read_text())
        if res.get("method") not in METHODS:
            continue
        if res.get("text_field") not in TEXT_FIELDS:
            print(f"skipping {p.parent.name}: gold text is only built for {TEXT_FIELDS}")
            continue
        runs.append((p.parent.name, res))
    return runs


def predict_tfidf(trval, gold, res):
    f = res["text_field"]
    model = tfidf.make_model(res["chosen_C"]).fit(trval[f], trval["class"])
    return model.predict(gold[f])


def predict_minilm(df, trval_mask, gold, res):
    import minilm_lr
    import torch
    from sentence_transformers import SentenceTransformer

    f = res["text_field"]
    X, _ = minilm_lr.get_embeddings(df[f].tolist(), f)          # cached from the training run
    clf = minilm_lr.make_model(res["chosen_C"]).fit(X[trval_mask], df.loc[trval_mask, "class"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = SentenceTransformer(res.get("encoder", minilm_lr.MODEL), device=device)
    enc.max_seq_length = res.get("max_seq_length", minilm_lr.MAX_SEQ)
    G = enc.encode(gold[f].tolist(), batch_size=64, normalize_embeddings=True,
                   convert_to_numpy=True).astype(np.float32)
    return clf.predict(G)


def predict_finetuned(run, gold, res, classes):
    import torch
    from transformers import AutoTokenizer
    import finetune_encoder as fe

    path = ROOT / "data" / "models" / run / "best.pt"
    if not path.exists():
        print(f"skipping {run}: {path} not found")
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(res["model"])
    ids = tok(gold[res["text_field"]].tolist(), truncation=True,
              max_length=res["hyperparameters"]["max_len"])["input_ids"]
    loader = fe.make_loader(ids, [0] * len(ids), range(len(ids)), 64, False, tok)
    model = fe.EncoderClassifier(res["model"], len(classes)).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return np.array([classes[i] for i in fe.predict(model, loader, device)])


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score(gold, y_pred, ref, classes, boot, seed):
    m = (gold[ref].notna() & gold[ref].ne("unclear")).to_numpy()
    sub = pd.DataFrame({"repo": gold.loc[m, "repo"].to_numpy(), "class": gold.loc[m, ref].to_numpy()})
    yp = np.asarray(y_pred)[m]
    cms = tfidf.repo_confusions(sub, yp, classes)
    macro = tfidf.macro_f1_from_cm(cms.sum(axis=0))
    scores = tfidf.bootstrap_macro_f1(cms, tfidf.boot_indices(len(cms), boot, seed))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {"n": int(m.sum()), "accuracy": accuracy_score(sub["class"], yp), "macro_f1": macro,
            "ci_lo": lo, "ci_hi": hi}, scores, sub["class"].to_numpy(), yp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="human", help="label source for per-class tables")
    ap.add_argument("--baseline", default="tfidf_text_clean", help="run for paired differences")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    gold, sources, annotators, times = load_gold()
    if args.reference not in sources:
        raise SystemExit(f"--reference {args.reference!r} not found; available: {sources}")

    df = pd.read_json(tfidf.DATA, lines=True).reset_index(drop=True)
    classes = sorted(df["class"].unique())
    overlap = set(gold["repo"]) & set(df["repo"])
    if overlap:
        print(f"WARNING: gold repos also in the training data: {sorted(overlap)}")
    trval_mask = df["split"].isin(["train", "val"]).to_numpy()
    trval = df[trval_mask]

    # 1) label agreement
    agree = agreement(gold, sources, times)
    (OUT / "agreement.json").write_text(json.dumps(agree, indent=2))
    print("Label agreement (unclear excluded):")
    for pair, v in agree["pairs"].items():
        print(f"  {pair:<28} n={v['n']:<4} accuracy={v['accuracy']:.3f}  kappa={v['kappa']:.3f}")
    print(f"  unclear: {agree['unclear']} | median s/issue: {times}\n")

    # 2) predictions for every run
    preds = {}
    for run, res in find_runs():
        print(f"predicting: {run}")
        if res["method"] == "tfidf_lr":
            preds[run] = predict_tfidf(trval, gold, res)
        elif res["method"] == "minilm_lr":
            preds[run] = predict_minilm(df, trval_mask, gold, res)
        else:
            p = predict_finetuned(run, gold, res, classes)
            if p is not None:
                preds[run] = p
    if not preds:
        raise SystemExit("No runs found in data/results/. Train the models first.")

    # 3) score against every label source
    rows, boot_scores = [], {}
    for run, y_pred in preds.items():
        for ref in sources:
            stats, scores, yt, yp = score(gold, y_pred, ref, classes, args.boot, args.seed)
            boot_scores[(run, ref)] = scores
            rows.append({"run": run, "reference": ref, **stats})
            if ref == args.reference:
                p, r, f1, sup = precision_recall_fscore_support(yt, yp, labels=classes, zero_division=0)
                pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f1, "support": sup}
                             ).to_csv(OUT / f"per_class_{run}.csv", index=False)

    summary = pd.DataFrame(rows)
    if args.baseline in preds:
        diffs = []
        for row in rows:
            d = boot_scores[(row["run"], row["reference"])] - boot_scores[(args.baseline, row["reference"])]
            base = summary.query("run == @args.baseline and reference == @row['reference']")["macro_f1"].iloc[0]
            lo, hi = np.percentile(d, [2.5, 97.5])
            diffs.append({"diff_vs_baseline": row["macro_f1"] - base, "diff_ci_lo": lo, "diff_ci_hi": hi})
        summary = pd.concat([summary, pd.DataFrame(diffs)], axis=1)
    else:
        print(f"NOTE: baseline run {args.baseline!r} not found; no paired differences.")
    summary.to_csv(OUT / "summary.csv", index=False)

    out_pred = gold[["id", "repo", "number"] + sources].copy()
    for run, y_pred in preds.items():
        out_pred[run] = y_pred
    out_pred.to_csv(OUT / "predictions.csv", index=False)

    # 4) print
    main_ref = summary[summary["reference"] == args.reference].sort_values("macro_f1", ascending=False)
    print(f"\nGold macro-F1 vs {args.reference} labels (n={main_ref['n'].iloc[0]}), 95% CI over repos:")
    for _, r in main_ref.iterrows():
        extra = (f" | vs {args.baseline}: {r['diff_vs_baseline']:+.3f} ({r['diff_ci_lo']:+.3f} to {r['diff_ci_hi']:+.3f})"
                 if "diff_vs_baseline" in r else "")
        print(f"  {r['run']:<40} {r['macro_f1']:.3f} ({r['ci_lo']:.3f} to {r['ci_hi']:.3f}) "
              f"acc {r['accuracy']:.3f}{extra}")
    print("\nMacro-F1 by reference:")
    print(summary.pivot(index="run", columns="reference", values="macro_f1").round(3).to_string())
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()