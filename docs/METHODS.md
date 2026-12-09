# Methods

This document explains the goal of the experiment, how the data was built, how each model was
trained and evaluated, and how to reproduce the results. Outcomes are in `docs/RESULTS.md`.

## Goal

Classify GitHub issues into one of nine types, from title and body only, on repositories the
models have never seen, and find out which technique works best.

- One label per issue: bug, feature, documentation, question, maintenance, security,
  performance, dependency or other. GitHub's API returns pull requests as issues too, so we drop them.
- Main metric: **macro-F1**, the unweighted mean of per-class F1 scores. It gives the rare
  classes the same weight as bug, which makes up 58% of the data, so a model cannot score well
  by predicting bug for everything.
- Methods: TF-IDF + logistic regression as the baseline, frozen MiniLM sentence embeddings +
  logistic regression, and two fine-tuned encoders (MiniLM and ModernBERT).
- Hypotheses
  - **H1:** frozen MiniLM embeddings beat TF-IDF by at least 0.03 macro-F1 on the test
    repositories, with a 95% interval of the difference that excludes zero.
  - **H2** (added with the fine-tuning extension): a fine-tuned encoder beats both TF-IDF and
    frozen MiniLM by at least 0.03.

## Problem definition

**In plain terms:** when someone opens an issue on GitHub, a maintainer has to read it and decide
what kind of issue it is (a bug report, a feature request, a question, and so on) before it can
be routed to the right person. This project trains models to make that decision automatically,
and tests whether they still work on projects they were never trained on.

**Formally,** this is a supervised, single-label, multi-class text classification problem:

- **Input:** the text $x$ of one issue (title, a blank line, then the body). No other metadata
  is used: no repository name, author or labels.
- **Output:** one class $y \in C$, where $C$ is the nine classes listed under Goal.
- **Training data:** pairs $(x_i, y_i)$ from the training repositories, with $y_i$ derived
  from the maintainers' labels by the fixed rules in step 2.
- **Objective:** learn $f: x \mapsto y$ with the highest macro-F1 on repositories that were
  not used for training. The logistic-regression models minimize class-weighted, regularized
  cross-entropy; the fine-tuned encoders minimize cross-entropy and are selected by validation
  macro-F1.
- **Constraints:** training, validation and test repositories never overlap; each issue gets
  exactly one class; test repositories are scored once, after all choices are made.

## Motivation

Many issues never get a type label: 25,103 of the 60,000 issues fetched for this project
(42%) had none. Labeling by hand costs maintainers time on every new issue, and unlabeled
issues are harder to route, search and count. An automatic classifier helps most on new or
small projects, which have no labeling history of their own. That is why every model here is
evaluated on repositories it has never seen.

## Manual solution

Done by hand, the task is what `docs/LABELING_GUIDE.md` describes: read the title, then the
body, decide what the author mainly reports or asks, and pick one of the nine classes, with a
tie-break order when two fit. The gold set (step 6) applies exactly this process to 150 issues,
and `src/gold/label_gold.py` is a small terminal tool that speeds it up to one key press per
issue.

## 1. Data collection

- Issues from 100 public repositories listed in `configs/repos.txt`, collected through the
  GitHub REST API: the 600 newest issues per repository (open and closed), so no single project
  dominates. 60,000 issues in total.
- Pull requests and bot-authored issues are removed at fetch time. Usernames are not stored.

## 2. Label mapping

Maintainers' labels are mapped to the nine classes by fixed rules
(`src/filtering/label_variants.py`). No model or LLM is involved, so the mapping is free and
fully reproducible (unlike the gold set, which involved LLM assistance).

1. Lowercase each label, strip emoji, and split it into whole words.
2. Skip labels about workflow or location rather than type (`needs-triage`, `platform/windows`).
3. Remove negated words ("Not a bug" does not count as bug).
4. Match distinctive words anywhere in a label (`bug`, `regression`, `cve`). Match ambiguous
   short words (`ci`, `build`, `docs`) only when they make up the whole label.
5. Merge enhancement into feature, since projects use the two terms interchangeably.
6. If several classes match, a fixed precedence picks one: other, security, dependency,
   performance, documentation, question, bug, feature, maintenance. This affects 1,808 issues
   (5.3%).
7. The same rules apply to every repository, with no per-repository overrides.

Issues labeled duplicate (490) and issues with no type label (25,103) are dropped, leaving
**34,407 issues from 99 repositories**.

## 3. Split by repository

Repositories, not issues, are assigned to training, validation and test: 69 / 15 / 15
repositories (23,851 / 5,728 / 4,828 issues). The test projects are therefore unseen. The
assignment is the best of 5,000 random candidates (seed 42), scored by how closely the class
shares match a 70/15/15 split (`src/training/split_data.py`).

## 4. Text preparation

The model input is the title, a blank line, then the body. Two versions are built
(`src/cleaning/clean_issues.py`):

- **Raw:** the text as written.
- **Clean:** leading title tags such as `[BUG]` or `docs(router):` removed, fenced code blocks
  replaced with `[CODE]`, URLs replaced with `[URL]`.

Comparing the two (an ablation) shows whether models rely on shortcuts such as templates, title
tags or links instead of the issue's content.

## 5. Models

All methods use the same split and text, and choose their settings on the validation
repositories only.

- **TF-IDF + logistic regression** (`src/training/baseline_tfidf.py`): word unigrams and bigrams
  (sublinear term frequency, minimum document frequency 3, fit on training repositories only).
- **Frozen MiniLM + logistic regression** (`src/training/minilm_lr.py`): each text is encoded by
  the pretrained `all-MiniLM-L6-v2` model (384 dimensions, mean pooling, L2-normalized, cut at
  256 tokens). The encoder is not changed; only the classifier is trained.
- Both use class-weighted logistic regression (L-BFGS, up to 1,000 iterations), with C chosen
  from {0.1, 1, 10} by validation macro-F1 and the chosen model refit on training + validation.
- **Fine-tuned encoders** (`src/training/finetune_encoder.py`, `finetune_modernbert.py`):
  MiniLM and ModernBERT-base with a classification layer on top, with all weights trained on the
  training repositories on a GPU (input cut at 256 tokens). After each epoch the model is scored
  on validation, and the checkpoint with the best validation macro-F1 is kept (early stopping).
  ModernBERT had a 60-minute training budget. Settings are recorded in each run's `results.json`.
- A majority-class predictor is reported as a floor.

## 6. Evaluation

- **Test repositories:** each method is scored once on the 15 test repositories, against
  maintainer labels.
- **Gold set:** 150 issues from 20 further repositories (`configs/gold-set-repos.txt`) that
  never appear in training, validation or test, sampled with an equal quota per maintainer
  class. The labels were initially set by Claude following `docs/LABELING_GUIDE.md`, from title
  and body only and without seeing maintainer labels or predictions, and left unchanged after
  human review. One issue labeled `unclear` is excluded. The gold set measures how well each
  model matches an independent reading of issues from new projects, and how well the maintainer
  labels themselves agree with it (accuracy and Cohen's κ).
- **Reported:** macro-F1 with 95% intervals from a paired bootstrap over repositories (1,000
  resamples, seed 42), accuracy, per-class precision, recall and F1, and confusion matrices.
  Test scores are also reported on the issues that matched exactly one class, as a check on
  the precedence rule.
- **Overfitting check:** every model is refit on the training repositories only and scored on
  train, validation, test and gold (`src/training/score_splits.py`). A large gap between
  training and unseen data shows how much a model memorizes its training repositories.

## Assumptions

- Maintainer labels reflect issue content well enough to learn from, despite noise.
- The fixed mapping rules are a reasonable definition of the nine classes.
- The 600 newest issues of a repository are representative of it.
- Results hold for the repositories studied, not necessarily for all of GitHub.

## Known limitations

- **Rare classes.** Dependency (412 issues, 1.2%) and security (742, 2.2%) are rare, because
  public trackers seldom hold such reports. Dependency has only 30 test issues from 4
  repositories, so its scores are unstable.
- **Noisy labels.** Labels reflect what maintainers chose to tag, not always the issue's
  content, and keeping only labeled issues favors well-triaged repositories.
- **Small gold set.** 149 scored issues from 20 repositories give intervals of about ±0.1. Its
  labels came from one LLM pass with one human review, so there is no independent
  inter-annotator agreement.
- **One split and limited tuning.** All results use the seed-42 split, and each fine-tuned
  model used a single set of training settings.
- **Narrow time window.** Fetching the newest issues covers only a short period for busy
  repositories.
- **One label per issue.** A single label cannot capture an issue with several intents, and a
  type says nothing about priority.

## Changes from the original plan

- **Fine-tuning added.** The plan compared TF-IDF and frozen MiniLM on CPU only and excluded
  fine-tuning. Fine-tuned MiniLM and ModernBERT were added afterwards on a GPU, together with H2.
- **Gold set from separate repositories.** The plan sampled the gold set from the test
  repositories. It was drawn from 20 additional repositories instead, so it is fully unseen.
- **Gold labels set by an LLM.** The plan was initially a human-labeled gold set. Instead, 
  Claude (Sonnet 5.5) labeled it following the same guide and human review left it unchanged. This saved time and applied
  the guide consistently, but means the labels are not an independent human annotation (see Known limitations).
- **Data shared.** The plan suggested to not redistribute issue text. However, processed data and models are
  now published as a release, for research use under GitHub's Acceptable Use Policies. This was necessary
  for reproducibility of the experiment.
- **Added:** the overfitting check and the figures in `docs/visuals/`.
- **Dropped:** extra split seeds (43, 44), the optional all-mpnet-base-v2 comparison, the
  manual error analysis and the sensitivity runs without the rarest classes.

## Reproducibility

The repository lists, label rules and split seed are in `configs/` and the code, so the same raw
data always gives the same labels, split and clean text. Re-fetching from GitHub returns
different issues, because the newest 600 per repository change over time. The data snapshot used
for the results is therefore published in the v1.0 release. With it, TF-IDF and frozen MiniLM
reproduce the reported results exactly; fine-tuned scores may differ slightly between GPUs.
Commands are in the README and in `docs/RESULTS.md` (Reproduce section).