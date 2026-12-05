# Results

Last updated: 2026-12-05

All numbers are on the 15 held-out test repositories (4,828 issues), scored once after
choosing C on validation. Split seed 42. Intervals are 95% bootstrap intervals over test
repositories (B = 1000, seed 42). Raw per-run files are in `data/results/` (git-ignored);
library versions are in each `results.json`.

## Hypothesis H1

> Frozen MiniLM embeddings + logistic regression beat TF-IDF + logistic regression by at
> least 0.03 macro-F1 on held-out repositories, with a 95% interval that excludes zero.

**Not supported.** MiniLM scored 0.075 *below* TF-IDF, and the interval for the difference
lies entirely below zero.

## Main comparison (macro-F1)

| Method | Text | C | Val | Test | Test 95% CI | Single-match only |
|---|---|---|---|---|---|---|
| Majority class | - | - | - | 0.084 | - | - |
| TF-IDF + LR | clean | 1 | 0.497 | **0.417** | 0.338 to 0.462 | 0.429 |
| MiniLM + LR | clean | 1 | 0.370 | 0.342 | 0.269 to 0.381 | 0.343 |
| TF-IDF + LR | raw | 10 | 0.482 | 0.412 | 0.338 to 0.444 | 0.433 |
| MiniLM + LR | raw | 1 | 0.356 | 0.334 | 0.263 to 0.373 | 0.338 |

Paired difference, MiniLM minus TF-IDF:

| Text | Difference | 95% CI |
|---|---|---|
| clean | -0.075 | -0.102 to -0.047 |
| raw | -0.079 | -0.107 to -0.042 |

## Cleaning ablation (A1)

Cleaning changed macro-F1 by +0.005 (TF-IDF) and +0.008 (MiniLM). Both are small and the
intervals overlap almost completely. There is no evidence that title tags, templates, code
blocks or URLs inflate scores on held-out repositories. A paired significance test for this
difference has not been run yet.

## Per-class F1 (test)

| Class | Test issues | TF-IDF clean | TF-IDF raw | MiniLM clean | MiniLM raw |
|---|---|---|---|---|---|
| bug | 2,946 | 0.828 | 0.867 | 0.637 | 0.631 |
| feature | 977 | 0.785 | 0.790 | 0.672 | 0.658 |
| documentation | 214 | 0.690 | 0.691 | 0.411 | 0.432 |
| maintenance | 171 | 0.456 | 0.484 | 0.423 | 0.396 |
| performance | 100 | 0.401 | 0.413 | 0.329 | 0.333 |
| question | 205 | 0.333 | 0.319 | 0.245 | 0.237 |
| other | 100 | 0.149 | 0.096 | 0.106 | 0.110 |
| security | 85 | 0.110 | 0.049 | 0.193 | 0.166 |
| dependency | 30 | 0.000 | 0.000 | 0.062 | 0.042 |

## Observations

- TF-IDF is stronger on the large, well-defined classes (bug, feature, documentation).
- MiniLM is slightly better on the two rarest classes (security, dependency), but with high
  recall and very low precision, so it over-predicts them. Its bug recall drops to 0.49
  (TF-IDF: 0.78).
- Macro-F1 is held down by three weak classes (other, security, dependency). The remaining
  six classes average about 0.58 F1 with TF-IDF.
- Dependency has only 30 test issues from 4 repositories, so its scores are unstable.
- Validation scores are higher than test scores for both methods, as expected with only
  15 test repositories (hence the wide intervals).

## Hypotheses, not yet tested

- General-purpose sentence embeddings capture what an issue is *about* rather than what
  *type* it is, so a linear classifier on top of them loses cue words such as "crash" or
  "please add". Test with the planned error analysis.
- Class-balanced weights on a weak representation cause over-prediction of rare classes.

## Not done yet

- Seeds 43 and 44 (robustness of the split)
- Gold check (150 hand-labeled test issues, label quality)
- Fine-tuned transformer
- Error analysis, learning curve, paired test for the cleaning ablation

## Reproduce

    python src/training/baseline_tfidf.py [--text-field text_raw]
    python src/training/minilm_lr.py      [--text-field text_raw]