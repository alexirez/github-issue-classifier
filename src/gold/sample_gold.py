"""Builds the gold-set sample: issues from the NEW gold repos, stratified by maintainer class.

python src/gold/sample_gold.py [--n 150] [--seed 42]

Reads   data/gold/raw/*.jsonl
        (fetch with: python src/fetch_issues.py --repos configs/gold-set-repos.txt --out data/gold/raw)
Writes  data/gold/gold_sample.jsonl    (sample WITH the maintainer class: do not open until you finish labeling)
        data/gold/gold_to_label.jsonl  (same issues, shuffled, WITHOUT maintainer labels: what you label)
        data/gold/pool_counts.csv      (issues available per repo and class)

Same filters and label rules as the training data (src/filtering): duplicates dropped, issues with no
type label dropped, maintainer labels mapped to one class. Every class gets an equal quota; a class with
fewer issues than its quota hands the shortfall to the other classes. Within a class, issues are drawn
round-robin across repos so no single repo dominates. Seeded: same input + same seed = same sample.
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "filtering"))
from label_variants import match_classes, should_drop  # noqa: E402

RAW_DIR = ROOT / "data" / "gold" / "raw"
OUT_DIR = ROOT / "data" / "gold"
REQUIRED = ("repo", "number", "labels", "title", "body")


def load_pool():
    seen, pool = set(), []
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(r, dict) or not all(k in r for k in REQUIRED):
                    continue
                key = (r["repo"], r["number"])
                if key in seen or not (r["title"] or "").strip() or should_drop(r["labels"]):
                    continue
                seen.add(key)
                matched = match_classes(r["labels"])
                if matched:
                    pool.append({**r, "id": f"{r['repo']}#{r['number']}",
                                 "class": matched[0], "matched_classes": matched})
    return pool


def allocate(avail, n):
    """Equal quota per class, capped by availability; leftovers go to the classes that still have issues."""
    quota = {c: 0 for c in avail}
    left = n
    while left and any(quota[c] < avail[c] for c in avail):
        for c in sorted(avail, key=lambda k: (avail[k], k)):      # scarcest classes first
            if left and quota[c] < avail[c]:
                quota[c] += 1
                left -= 1
    return quota


def pick(by_repo, k):
    """Take k issues round-robin across repos (each repo's list is already shuffled)."""
    repos = sorted(by_repo)
    queues = {r: list(by_repo[r]) for r in repos}
    out = []
    while len(out) < k:
        progressed = False
        for r in repos:
            if queues[r] and len(out) < k:
                out.append(queues[r].pop())
                progressed = True
        if not progressed:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="gold sample size")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not list(RAW_DIR.glob("*.jsonl")):
        raise SystemExit(f"No files in {RAW_DIR}. Fetch the gold repos first (see the docstring).")
    pool = load_pool()
    rng = random.Random(args.seed)

    by_class = defaultdict(lambda: defaultdict(list))
    for r in pool:
        by_class[r["class"]][r["repo"]].append(r)
    for c in sorted(by_class):                                    # deterministic shuffle
        for repo in sorted(by_class[c]):
            rng.shuffle(by_class[c][repo])

    avail = {c: sum(len(v) for v in by_class[c].values()) for c in by_class}
    quota = allocate(avail, args.n)
    sample = []
    for c in sorted(by_class):
        sample += pick(by_class[c], quota[c])

    with open(OUT_DIR / "pool_counts.csv", "w", newline="", encoding="utf-8") as f:
        classes = sorted(by_class)
        w = csv.writer(f)
        w.writerow(["repo"] + classes)
        for repo in sorted({r["repo"] for r in pool}):
            w.writerow([repo] + [len(by_class[c].get(repo, [])) for c in classes])

    with open(OUT_DIR / "gold_sample.jsonl", "w", encoding="utf-8") as f:
        for r in sample:
            f.write(json.dumps({k: r[k] for k in ("id", "repo", "number", "url", "title", "body", "labels",
                                                  "class", "matched_classes") if k in r}) + "\n")
    shuffled = sample[:]
    rng.shuffle(shuffled)
    with open(OUT_DIR / "gold_to_label.jsonl", "w", encoding="utf-8") as f:
        for r in shuffled:
            f.write(json.dumps({k: r[k] for k in ("id", "repo", "number", "title", "body")}) + "\n")

    target = args.n / max(1, len(avail))
    print(f"Pool: {len(pool)} usable issues from {len({r['repo'] for r in pool})} repos\n")
    print(f"{'class':<15}{'available':>10}{'repos':>7}{'sampled':>9}")
    for c in sorted(avail, key=lambda k: -avail[k]):
        flag = "   <-- thin (below the equal share)" if avail[c] < target else ""
        print(f"{c:<15}{avail[c]:>10}{len(by_class[c]):>7}{quota[c]:>9}{flag}")
    print(f"{'TOTAL':<15}{len(pool):>10}{'':>7}{len(sample):>9}")
    per_repo = Counter(r["repo"] for r in sample)
    print("\nSampled per repo:", ", ".join(f"{r.split('/')[-1]}={n}" for r, n in sorted(per_repo.items())))
    if len(sample) < args.n:
        print(f"\nWARNING: only {len(sample)} of {args.n} issues available. Add repos (spares in the repo list).")
    print(f"\nWrote {OUT_DIR / 'gold_to_label.jsonl'} (label this) and gold_sample.jsonl (keep closed until done)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()