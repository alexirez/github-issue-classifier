See [Reproduce section](#reproduce) to recreate these results.

## Summary

**The best technique is TF-IDF + logistic regression on cleaned text.** It has the highest
macro-F1 on the gold set (0.519, issues from 20 projects never seen in training) and ties for
the best score on the held-out test repositories (0.417). It is also the cheapest method to
train and run.

- **Frozen MiniLM + LR** is statistically tied with TF-IDF on the gold set (0.48 to 0.50) but
  clearly weaker on the test repositories (0.34).
- **TF-IDF on raw text** matches the cleaned version on the test repositories but drops 0.10
  macro-F1 on the gold set.
- **Fine-tuned MiniLM** matches TF-IDF on the test repositories (0.407) but scores
  significantly below it on the gold set (0.396).
- **Fine-tuned ModernBERT**, the largest and slowest model, is no better than fine-tuned
  MiniLM on either set (test 0.391, gold 0.384).

Bigger and more flexible models did not help: the more closely a model fits the maintainers'
labels, the less it agrees with an independent reading of issues from new projects.

## Gold set

150 issues from 20 repositories that never appear in training, validation or test, sampled
with an equal quota per maintainer class. The labels were initially set by Claude following
`docs/LABELING_GUIDE.md`, and left unchanged after human review. One issue was
labeled `unclear` and excluded, leaving 149. Intervals are 95% bootstrap intervals over the 20
gold repositories (B = 1000, seed 42); differences are paired (same resampled repositories).

| Method | Text | Accuracy | Macro-F1 | 95% CI | Difference vs TF-IDF clean |
|---|---|---|---|---|---|
| TF-IDF + LR | clean | **0.617** | **0.519** | 0.415 to 0.604 | - |
| Frozen MiniLM + LR | raw | 0.544 | 0.501 | 0.424 to 0.604 | -0.018 (-0.120 to +0.101) |
| Frozen MiniLM + LR | clean | 0.523 | 0.483 | 0.405 to 0.578 | -0.036 (-0.127 to +0.070) |
| TF-IDF + LR | raw | 0.597 | 0.420 | 0.366 to 0.515 | -0.099 (-0.180 to +0.032) |
| Fine-tuned MiniLM | clean | 0.517 | 0.396 | 0.316 to 0.500 | -0.124 (-0.191 to -0.018) |
| Fine-tuned ModernBERT | clean | 0.456 | 0.384 | 0.304 to 0.491 | -0.135 (-0.209 to -0.026) |

For reference, the maintainers' own labels match the gold labels on 64.4% of issues
(Cohen's κ = 0.60), so the best model agrees with the gold labels almost as often as the
maintainers do. Every method scores higher against the gold labels than against the
maintainers' labels on the same issues.

Because the gold sample is class-balanced, its accuracy is not comparable to accuracy on the
test repositories (about 60% bugs). Compare macro-F1 instead.

## Overfitting check

Tests were also run on the training set to determine if overfitting took place. Every run was
refit on the training split only, so the training score is in-sample and the others are not.
Train, validation and test use maintainer labels; gold uses the gold labels.

| Method | Text | Train | Val | Test | Gold | Train - test |
|---|---|---|---|---|---|---|
| TF-IDF + LR | raw | 0.974 | 0.482 | 0.410 | 0.420 | 0.565 |
| Fine-tuned MiniLM | clean | 0.909 | 0.462 | 0.407 | 0.396 | 0.501 |
| TF-IDF + LR | clean | 0.850 | 0.497 | 0.409 | 0.519 | 0.441 |
| Fine-tuned ModernBERT | clean | 0.784 | 0.446 | 0.391 | 0.384 | 0.393 |
| Frozen MiniLM + LR | raw | 0.545 | 0.356 | 0.333 | 0.501 | 0.212 |
| Frozen MiniLM + LR | clean | 0.542 | 0.369 | 0.344 | 0.483 | 0.198 |

Values are macro-F1. TF-IDF and frozen MiniLM test scores differ slightly from the main
comparison below, which refits on train + validation.

Overfitting clearly took place, with the most affected being TF-IDF on raw text, followed by
fine-tuned MiniLM. Frozen MiniLM shows the smallest gap because a linear classifier on fixed
embeddings cannot fit the training set closely. During fine-tuning, training loss kept falling
while validation macro-F1 levelled off after 2-3 epochs (MiniLM: best epoch 6 of 8;
ModernBERT: best epoch 2, stopped at 4).

Fine-tuning beat the frozen encoder on the test repositories (+0.06, maintainer labels) but
not on the gold set. This suggests the fine-tuned models learned the maintainers' labeling
conventions rather than issue content. The gold intervals are about ±0.1, so this is a
pattern, not a significant result.

## Data cleaning

Two kinds of cleaning were applied:

- **Labels.** Maintainers' labels were mapped to nine classes by fixed rules
  (`src/filtering/label_variants.py`): workflow and location labels skipped, negation
  handled, one class chosen by precedence. Issues without a type label, and duplicates, were
  dropped.
- **Text.** Leading title tags and prefixes (`[BUG]`, `docs(router):`) were removed, fenced
  code blocks replaced with `[CODE]` and URLs with `[URL]` (`src/cleaning/clean_issues.py`).

Text cleaning mattered most for TF-IDF on new projects. On the test repositories it changed
macro-F1 by only +0.005 (TF-IDF) and +0.008 (MiniLM). On the gold set it was worth +0.10 for
TF-IDF (0.420 to 0.519), the largest single effect in the gold results, and it is what makes
TF-IDF the best method there: on raw text it ranks fourth. The paired interval still includes
zero (-0.180 to +0.032), so the gain is likely but not proven.

The overfitting check suggests why: on raw text, TF-IDF fits the training set almost
perfectly (0.974) by memorizing repository-specific surface features such as template text,
links and code, which do not carry over to other projects. Cleaning removes many of these.
For frozen MiniLM, cleaning made no clear difference on either set.

## Maintainer label quality

The labels used for training are noisy, which limits every method:

- Maintainer labels match the gold labels on only 64.4% of issues (κ = 0.60).
- Many issues carry four or five labels mixing type, area, status and priority, rather than one
  specific type. When several type classes match, the mapping keeps one by a fixed precedence,
  so the training label does not always reflect the main intent of the issue.
- Some labels reflect how an issue was resolved (for example "works as intended") rather than
  what the author reported.

This makes the classification target partly a prediction of each project's labeling habits,
not just of issue content. It also explains why models that fit the training labels more
closely do worse on the gold set.

## Held-out test repositories

15 test repositories (4,828 issues), maintainer labels, scored once after choosing C on
validation. Split seed 42. Intervals are 95% bootstrap intervals over test repositories
(B = 1000, seed 42). Raw per-run files are in `data/results/` (git-ignored, but you can find it under Releases).

| Method | Text | C | Val | Test | Test 95% CI | Single-match only |
|---|---|---|---|---|---|---|
| Majority class | - | - | - | 0.084 | - | - |
| TF-IDF + LR | clean | 1 | 0.497 | **0.417** | 0.338 to 0.462 | 0.429 |
| TF-IDF + LR | raw | 10 | 0.482 | 0.412 | 0.338 to 0.444 | 0.433 |
| Fine-tuned MiniLM | clean | - | 0.462 | 0.407 | - | - |
| Fine-tuned ModernBERT | clean | - | 0.446 | 0.391 | - | - |
| Frozen MiniLM + LR | clean | 1 | 0.370 | 0.342 | 0.269 to 0.381 | 0.343 |
| Frozen MiniLM + LR | raw | 1 | 0.356 | 0.334 | 0.263 to 0.373 | 0.338 |

Fine-tuned models use their best-validation checkpoint (no refit on train + validation);
their intervals are in each run's `results.json`.

### Per-class F1 (test)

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

TF-IDF is stronger on the large, well-defined classes. Frozen MiniLM is slightly better on the
two rarest classes, but by over-predicting them (high recall, very low precision). Three weak
classes (other, security, dependency) hold macro-F1 down; the other six average about 0.58 F1
with TF-IDF. Dependency has only 30 test issues from 4 repositories, so its scores are unstable.

## Hypotheses

- **H1: frozen MiniLM + LR beats TF-IDF + LR by at least 0.03 macro-F1 on held-out
  repositories.** Not supported. On the test repositories MiniLM scored 0.075 below TF-IDF
  (clean text, 95% CI -0.102 to -0.047). On the gold set the two are statistically tied.
- **H2: a fine-tuned encoder beats both TF-IDF and frozen MiniLM by at least 0.03.** Not
  supported. Fine-tuned MiniLM beat frozen MiniLM on the test repositories but fell 0.010 short
  of TF-IDF, and on the gold set both fine-tuned models scored significantly below TF-IDF.

## Reproduce

- Run all commands from the repo root.
- The first run downloads MiniLM and ModernBERT from Hugging Face (about 700 MB)

> [!NOTE]
> **Download data-v1.zip from Releases and extract it** to make this faster. Otherwise, you'd have to train the models, run the tests, and generate the graphs yourself. The zip contains the cached embeddings, results, the gold set (required for some scripts to run), and all processed issues data to save you many hours.

### Compare all results at once (fastest)

If you have the data extracted, this will run relatively quickly since cached embeddings are included in the zip to avoid re-encoding.

    python src/gold/evaluate_gold.py

Prints every model's accuracy and macro-F1 on the gold set, ranked best first, with 95%
intervals and the paired difference to TF-IDF on cleaned text. Must have the `data/` folder populated.

This route skips retraining to save you ~2 hours and shows almost all results. Everything after this is optional if you want to view in more depth.

### Fetch data

Add a github token in the .env (GITHUB_TOKEN=) for higher hourly limits, then run:

    python src/fetch_issues.py

Note that fetching new data means the results of the experiment will differ.

### Data cleaning, analysis and train-test splitting

Map maintainer labels to the nine classes (one class per issue):

    python src/filtering/filter_issues.py

We can learn about the data's class distribution:

    python src/analyze_data.py

Generate the repository-level train/val/test split:

    python src/training/split_data.py

Build the model input text (raw and cleaned versions):

    python src/cleaning/clean_issues.py

From here, we would retrain and then evaluate results (the "Compare all results" section above does this)

### Train from scratch (hours)

If you want to test or train yourself, run the commands below to overwrite the weights provided. CUDA GPU required.

    python src/training/baseline_tfidf.py
    python src/training/baseline_tfidf.py --text-field text_raw
    python src/training/minilm_lr.py
    python src/training/minilm_lr.py --text-field text_raw
    python src/training/finetune_encoder.py       # fine-tuned MiniLM
    python src/training/finetune_modernbert.py    # fine-tuned ModernBERT

### Build the figures (1 minute)

To regenerate the graphs/figures in this project, run the following:

    python src/visualization/make_figures.py   # builds every figure into docs/visuals/
