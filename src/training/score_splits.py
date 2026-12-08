"""Overfitting check: macro-F1 of every run on its training repos vs validation, test and gold.

python src/training/score_splits.py

Reads   data/processed/cleaned_issues.jsonl
        data/results/<run>/results.json      (chosen C, encoder, text field, training history)
        data/models/<run>/best.pt            (fine-tuned weights)
        data/results/gold/summary.csv        (optional: gold macro-F1 vs human labels)
Writes  data/results/overfit_check.csv

Every run is fitted on the train split only, so train is in-sample and val / test / gold are not:
  - TF-IDF and frozen MiniLM: refit on train with the chosen C (the reported test scores in
    RESULTS.md come from a train + val refit, so val/test here differ slightly)
  - fine-tuned encoders: the saved best-validation checkpoint (trained on train only)
Train / val / test use maintainer labels; gold uses the human labels.
Overfitting shows as a train score far above val/test/gold, compared with the other methods.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

import baseline_tfidf as tfidf
from baseline_tfidf import DATA, ROOT

RESULTS = ROOT / "data" / "results"
SPLITS = ("train", "val", "test")
METHODS = ("tfidf_lr", "minilm_lr", "finetuned_encoder")


def predict_all(run, res, df, classes):
    """Predictions for every row of df, from a model that saw only the train split."""
    f = res["text_field"]
    train = (df["split"] == "train").to_numpy()
    if res["method"] == "tfidf_lr":
        model = tfidf.make_model(res["chosen_C"]).fit(df.loc[train, f], df.loc[train, "class"])
        return model.predict(df[f])
    if res["method"] == "minilm_lr":
        import minilm_lr
        X, _ = minilm_lr.get_embeddings(df[f].tolist(), f)          # cached
        clf = minilm_lr.make_model(res["chosen_C"]).fit(X[train], df.loc[train, "class"])
        return clf.predict(X)

    import torch
    from transformers import AutoTokenizer
    import finetune_encoder as fe
    path = ROOT / "data" / "models" / run / "best.pt"
    if not path.exists():
        print(f"  skipping: {path} not found")
        return None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(res["model"])
    ids = tok(df[f].tolist(), truncation=True, max_length=res["hyperparameters"]["max_len"])["input_ids"]
    loader = fe.make_loader(ids, [0] * len(ids), range(len(ids)), 128, False, tok)
    model = fe.EncoderClassifier(res["model"], len(classes)).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return np.array([classes[i] for i in fe.predict(model, loader, device)])


def main():
    df = pd.read_json(DATA, lines=True).reset_index(drop=True)
    classes = sorted(df["class"].unique())

    gold = {}
    gold_path = RESULTS / "gold" / "summary.csv"
    if gold_path.exists():
        g = pd.read_csv(gold_path)
        g = g[g["reference"] == "human"]
        gold = dict(zip(g["run"], g["macro_f1"]))
    else:
        print(f"NOTE: {gold_path} not found; run src/gold/evaluate_gold.py for the gold column.")

    rows = []
    for p in sorted(RESULTS.glob("*/results.json")):
        res = json.loads(p.read_text())
        run = p.parent.name
        if res.get("method") not in METHODS:
            continue
        print(f"scoring: {run}")
        y_pred = predict_all(run, res, df, classes)
        if y_pred is None:
            continue
        y_pred = np.asarray(y_pred)
        row = {"run": run}
        for s in SPLITS:
            m = (df["split"] == s).to_numpy()
            y_true = df.loc[m, "class"]
            row[f"{s}_macro_f1"] = f1_score(y_true, y_pred[m], average="macro", labels=classes)
            row[f"{s}_acc"] = accuracy_score(y_true, y_pred[m])
        row["gold_macro_f1"] = gold.get(run, np.nan)
        row["train_minus_val"] = row["train_macro_f1"] - row["val_macro_f1"]
        row["train_minus_test"] = row["train_macro_f1"] - row["test_macro_f1"]
        if res["method"] == "finetuned_encoder":
            row["best_epoch"], row["epochs_run"] = res["best_epoch"], res["epochs_run"]
            for h in res["history"]:
                print(f"  epoch {h['epoch']}: train loss {h['train_loss']:.4f} | val macro-F1 {h['val_macro_f1']:.4f}")
        rows.append(row)

    out = pd.DataFrame(rows).sort_values("train_minus_test", ascending=False)
    out.to_csv(RESULTS / "overfit_check.csv", index=False)
    cols = ["run", "train_macro_f1", "val_macro_f1", "test_macro_f1", "gold_macro_f1",
            "train_minus_val", "train_minus_test"]
    print("\nMacro-F1 by split (train/val/test: maintainer labels, gold: human labels):")
    print(out[cols].round(3).to_string(index=False))
    print(f"\nWrote {RESULTS / 'overfit_check.csv'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()