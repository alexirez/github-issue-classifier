"""Fine-tune a pretrained encoder end to end (default: same all-MiniLM-L6-v2 as frozen run).

python src/training/finetune_encoder.py [--model sentence-transformers/all-MiniLM-L6-v2]
                                        [--text-field text_clean] [--max-epochs 8] [--patience 2]
                                        [--lr 5e-5] [--head-lr 1e-3] [--batch-size 32]

Reads   data/processed/cleaned_issues.jsonl
        data/results/tfidf_<text-field>/predictions.csv     (paired comparison, if present)
        data/results/minilm_<text-field>/predictions.csv    (paired comparison, if present)
Writes  data/models/<run>/best.pt        (best-validation weights, git-ignored)
        data/results/<run>/              (results.json, per_class.csv, confusion.csv, predictions.csv)

What is held equal with the frozen MiniLM run: split, text field, 256 word-piece cap, mean pooling
+ L2 normalisation, class-balanced weights N / (K * n_k), macro-F1, bootstrap draws.
What differs: the encoder is trained (that is the one variable under test), so the settings tuned on
validation are the learning rates, the number of epochs (early stopping on validation macro-F1) and
nothing else. The best-validation checkpoint is used as is (no refit on train + val).
Training is seeded but not bit-for-bit reproducible across GPUs/library versions.
"""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from baseline_tfidf import (DATA, ROOT, boot_indices, bootstrap_macro_f1, log_time, macro_f1_from_cm, repo_confusions)

H2_MARGIN = 0.03


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EncoderClassifier(nn.Module):
    """Encoder -> mean pooling -> L2 normalise -> dropout -> linear head (same pooling as the frozen run)."""

    def __init__(self, name, n_classes, dropout=0.1):
        super().__init__()
        config = AutoConfig.from_pretrained(name)
        # Some ModernBERT versions try torch.compile, which needs Triton (unavailable on Windows)
        if hasattr(config, "reference_compile"):
            config.reference_compile = False
        self.enc = AutoModel.from_pretrained(name, config=config)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.enc.config.hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        return self.head(self.drop(F.normalize(pooled.float(), dim=-1)))


def make_loader(ids, labels, rows, batch_size, shuffle, tok):
    def collate(batch):
        padded = tok.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt")
        return padded["input_ids"], padded["attention_mask"], torch.tensor([labels[i] for i in batch])
    return DataLoader([int(r) for r in rows], batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, num_workers=0)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    out = []
    for input_ids, mask, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(input_ids.to(device), mask.to(device))
        out.append(logits.argmax(dim=-1).cpu())
    return torch.cat(out).numpy()


def paired_vs(label, pred_path, test, classes, macro, scores, idx):
    """Paired bootstrap against another method's saved test predictions (same repo draws)."""
    if not pred_path.exists():
        print(f"NOTE: {pred_path} not found; skipping the comparison with {label}.")
        return None
    base = pd.read_csv(pred_path).set_index(["repo", "number"])["y_pred"]
    y_base = base.reindex(pd.MultiIndex.from_arrays([test["repo"], test["number"]])).to_numpy()
    if pd.isna(y_base).any():
        raise SystemExit(f"{pred_path} does not cover the same test issues. Re-run that method.")
    cms_b = repo_confusions(test, y_base, classes)
    base_macro = macro_f1_from_cm(cms_b.sum(axis=0))
    diff = scores - bootstrap_macro_f1(cms_b, idx)
    d = macro - base_macro
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"baseline_macro_f1": base_macro, "diff": d, "diff_ci95": [lo, hi],
            "passes_h2_bar": bool(d >= H2_MARGIN and lo > 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--text-field", default="text_clean",
                    choices=["text_raw", "text_clean", "text_notemplate"])
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="classification head learning rate")
    ap.add_argument("--max-epochs", type=int, default=8)
    ap.add_argument("--patience", type=int, default=2, help="stop after this many epochs without val gain")
    ap.add_argument("--max-minutes", type=float, default=None,
            help="training time budget: stop once the next epoch would exceed it")
    ap.add_argument("--seed", type=int, default=42, help="training seed")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--boot-seed", type=int, default=42, help="must match the baselines for pairing")
    args = ap.parse_args()
    f = args.text_field

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: CUDA not available; fine-tuning on CPU will be very slow.")
    set_seed(args.seed)
    run = f"ft_{Path(args.model).name}_{f}"
    weights_dir = ROOT / "data" / "models" / run
    out = ROOT / "data" / "results" / run
    weights_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    best_path = weights_dir / "best.pt"

    df = pd.read_json(DATA, lines=True).reset_index(drop=True)
    classes = sorted(df["class"].unique())
    cid = {c: i for i, c in enumerate(classes)}
    y = df["class"].map(cid).to_numpy()
    rows = {s: np.where(df["split"] == s)[0] for s in ("train", "val", "test")}
    test = df.iloc[rows["test"]]
    print(f"run: {run} | device: {device} | train {len(rows['train'])}, "
          f"val {len(rows['val'])}, test {len(rows['test'])}")

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(df[f].tolist(), truncation=True, max_length=args.max_len)["input_ids"]
    train_dl = make_loader(ids, y, rows["train"], args.batch_size, True, tok)
    val_dl = make_loader(ids, y, rows["val"], 128, False, tok)
    test_dl = make_loader(ids, y, rows["test"], 128, False, tok)

    # class-balanced weights, w_k = N / (K * n_k): the same rule as class_weight="balanced"
    counts = np.bincount(y[rows["train"]], minlength=len(classes))
    weights = torch.tensor(len(rows["train"]) / (len(classes) * counts), dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = EncoderClassifier(args.model, len(classes)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([
        {"params": model.enc.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.head_lr},
    ], weight_decay=0.01)
    total_steps = len(train_dl) * args.max_epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    # ---- train with early stopping on validation macro-F1 -------------------------------------
    best_f1, best_epoch, history = -1.0, 0, []
    train_start = time.time()
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for input_ids, mask, labels in train_dl:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(input_ids.to(device), mask.to(device))
            loss = loss_fn(logits.float(), labels.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.item()
        val_pred = predict(model, val_dl, device)
        val_f1 = f1_score(y[rows["val"]], val_pred, average="macro", labels=list(range(len(classes))))
        improved = val_f1 > best_f1 + 1e-4
        history.append({"epoch": epoch, "train_loss": running / len(train_dl), "val_macro_f1": val_f1})
        print(f"epoch {epoch}: train loss {running / len(train_dl):.4f} | val macro-F1 {val_f1:.4f} "
              f"| {time.time() - t0:.0f}s{' *' if improved else ''}")
        if improved:
            best_f1, best_epoch = val_f1, epoch
            torch.save(model.state_dict(), best_path)
        elif epoch - best_epoch >= args.patience:
            print(f"no validation gain for {args.patience} epochs: stopping early")
            break
        if args.max_minutes and (time.time() - train_start) + (time.time() - t0) > args.max_minutes * 60:
            print(f"time budget of {args.max_minutes:g} min reached: stopping")
            break

    # ---- score the test repos once, with the best-validation weights --------------------------
    train_seconds = time.time() - train_start
    log_time(run, train_seconds, f"epochs_run={len(history)}, best_epoch={best_epoch}, device={device}")
    model.load_state_dict(torch.load(best_path, map_location=device))
    y_pred = np.array([classes[i] for i in predict(model, test_dl, device)])
    y_true = test["class"].to_numpy()
    macro = f1_score(y_true, y_pred, average="macro", labels=classes)
    single = test["matched_classes"].map(len).to_numpy() == 1
    macro_single = f1_score(y_true[single], y_pred[single], average="macro", labels=classes)

    cms = repo_confusions(test, y_pred, classes)
    idx = boot_indices(len(cms), args.boot, args.boot_seed)
    scores = bootstrap_macro_f1(cms, idx)
    lo, hi = np.percentile(scores, [2.5, 97.5])

    paired = {
        "vs_tfidf": paired_vs("TF-IDF", ROOT / "data" / "results" / f"tfidf_{f}" / "predictions.csv",
                              test, classes, macro, scores, idx),
        "vs_frozen_minilm": paired_vs("frozen MiniLM", ROOT / "data" / "results" / f"minilm_{f}" / "predictions.csv",
                                      test, classes, macro, scores, idx),
    }
    parts = [paired["vs_tfidf"], paired["vs_frozen_minilm"]]
    h2 = bool(all(p and p["passes_h2_bar"] for p in parts)) if all(parts) else None

    # ---- save ---------------------------------------------------------------------------------
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    pd.DataFrame({"class": classes, "precision": p, "recall": r, "f1": f1, "support": sup}
                 ).to_csv(out / "per_class.csv", index=False)
    pd.DataFrame(confusion_matrix(y_true, y_pred, labels=classes), index=classes, columns=classes
                 ).to_csv(out / "confusion.csv")
    pd.DataFrame({"repo": test["repo"], "number": test["number"], "y_true": y_true, "y_pred": y_pred}
                 ).to_csv(out / "predictions.csv", index=False)
    results = {
        "method": "finetuned_encoder", "model": args.model, "text_field": f, "device": device,
        "hyperparameters": {"lr": args.lr, "head_lr": args.head_lr, "batch_size": args.batch_size,
                            "max_len": args.max_len, "max_epochs": args.max_epochs,
                            "patience": args.patience, "max_minutes": args.max_minutes,
                            "seed": args.seed, "dropout": 0.1, "weight_decay": 0.01, "warmup": 0.06, 
                            "precision": "bf16 autocast" if device == "cuda" else "fp32"},
        "n_parameters": n_params, "best_epoch": best_epoch, "epochs_run": len(history), "history": history,
        "best_val_macro_f1": best_f1, 
        "train_seconds": train_seconds,
        "test_macro_f1": macro, "test_macro_f1_single_match_only": macro_single,
        "test_accuracy": accuracy_score(y_true, y_pred),
        "bootstrap": {"B": args.boot, "seed": args.boot_seed, "ci95": [lo, hi]},
        "paired": paired, "H2_supported": h2,
        "n_train": len(rows["train"]), "n_val": len(rows["val"]), "n_test": len(rows["test"]),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
    }
    (out / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\nTEST macro-F1 = {macro:.4f}  (95% CI {lo:.4f} to {hi:.4f}) | single-match-only = {macro_single:.4f}")
    for label, key in (("TF-IDF", "vs_tfidf"), ("frozen MiniLM", "vs_frozen_minilm")):
        c = paired[key]
        if c:
            print(f"vs {label} ({c['baseline_macro_f1']:.4f}): difference {c['diff']:+.4f} "
                  f"(95% CI {c['diff_ci95'][0]:+.4f} to {c['diff_ci95'][1]:+.4f})")
    if h2 is not None:
        print(f"H2 (beats BOTH by >= {H2_MARGIN}, CIs exclude 0): {'SUPPORTED' if h2 else 'NOT supported'}")
    print(pd.read_csv(out / "per_class.csv").round(3).to_string(index=False))
    print(f"\nWrote {out}\nWeights: {best_path}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()