<h1 align="center">Cross-Repository GitHub Issue Classification</h1>

<p align="center">
  GitHub issue classification: bug, feature, documentation, question, maintenance,
security, performance, dependency or other.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white" alt="Python 3.14">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch with CUDA">
  <img src="https://img.shields.io/badge/scikit--learn-TF--IDF%20%2B%20LR-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <a href="https://github.com/alexirez/github-issue-classifier/releases/tag/v1.0"><img src="https://img.shields.io/badge/data%20%26%20models-v1.0-2ea44f" alt="Data and models v1.0"></a>
</p>

<p align="center">
  <a href="#setup">Setup</a> · <a href="#run">Run</a> · <a href="docs/RESULTS.md">Results</a> · <a href="docs/METHODS.md">Methods</a>
</p>

**Introduction:** Predicts the type of a GitHub issue from its title and body, and tests results on projects 
the model has never seen. TF-IDF with
logistic regression, frozen MiniLM sentence embeddings with logistic regression, and
fine-tuned transformer encoders (MiniLM and ModernBERT) are compared to learn the best use cases for classification.

**Key findings:** TF-IDF + logistic regression on cleaned text is the best method, with macro-F1
0.519 on 150 hand-checked issues from 20 unseen repositories, and it is also the cheapest technique to deploy.
Larger and fine-tuned models did not improve results, likely because they fit the maintainers' noisy labeling 
conventions instead of the issue content. 

Full results: [docs/RESULTS.md](docs/RESULTS.md).

![Macro-F1 on unseen repositories](docs/visuals/macro_f1_compared.png)
---
![Confusion matrices of TF-IDF + LR on cleaned text](docs/visuals/confusion_tfidf_text_clean.png)
---
![Per-class F1 by run](docs/visuals/per_class_f1.png)
---
![Fit on training repositories vs unseen data](docs/visuals/overfitting.png)
---
![Maintainer labels vs gold labels](docs/visuals/label_agreement.png)

## Documentation

- [docs/METHODS.md](docs/METHODS.md): methods and design decisions
- [docs/RESULTS.md](docs/RESULTS.md): all results, tables and how to reproduce them
- [docs/LABELING_GUIDE.md](docs/LABELING_GUIDE.md): manual solution and labeling guide for people and AI agents

## Requirements

- Python 3.14.5
- About 3 GB of disk space for the data, models and downloaded encoders
- For fine-tuning: an NVIDIA GPU with CUDA. Evaluation and the two logistic-regression
  methods run on a CPU.

Easily set everything up with the commands in Setup section below.

## Repository layout
The repository contains scripts for fetching data, cleaning it, labeling and counting issue types, and various training and testing scripts alongside various scripts to generate graphs showing final results. You can safely ignore most of the code and focus on the training and testing scripts, as those are the primary focus of the experiment.

    configs/            repository lists (training pool and gold-set pool)
    docs/               methods, results, labeling guide, figures (docs/visuals/)
    src/fetch_issues.py download issues through the GitHub REST API
    src/filtering/      label mapping rules and filtering
    src/cleaning/       model input text (raw and cleaned)
    src/training/       repository-level split, the three methods, overfitting check
    src/gold/           gold-set sampling, labeling tool and evaluation
    src/visualization/  figures
    data/               not in git: download from the release (see Setup below)

## Setup

1. Clone the repository:

       git clone https://github.com/alexirez/github-issue-classifier.git
       cd github-issue-classifier

2. Install PyTorch, then the other dependencies. The first command installs the CUDA build of
   PyTorch (CUDA is included; you only need a recent NVIDIA driver). On macOS, or without an
   NVIDIA GPU, use `pip install torch` instead.

       pip install torch --index-url https://download.pytorch.org/whl/cu132  # Installs pytorch with CUDA build
       pip install -r requirements.txt

3. Download `data-v1.0.zip` from the
   [v1.0 release](https://github.com/alexirez/github-issue-classifier/releases/tag/v1.0)
   and extract it into the repository root, so that `data/` sits next to `src/`.

## Run

- All commands run from repository root
- First run downloads MiniLM and ModernBERT from Hugging Face (about 700 MB)
- The model weights and cleaned dataset are in the Release, only run the training and cleaning sections if you want to test with your own data

**Compare all models on the gold set** (minutes):

    python src/gold/evaluate_gold.py

**Overfitting check** (slow without GPU):

    python src/training/score_splits.py

**Building the figures** in `docs/visuals/`:

    python src/visualization/make_figures.py

**Train every model again** (2 to 3 hours with a GPU). The release already contains the trained models so this is optional. These scripts always retrain from scratch and
overwrite `data/results/` and `data/models/`, so back those folders up first if you choose to retrain.

    python src/training/baseline_tfidf.py
    python src/training/baseline_tfidf.py --text-field text_raw
    python src/training/minilm_lr.py
    python src/training/minilm_lr.py --text-field text_raw
    python src/training/finetune_encoder.py
    python src/training/finetune_modernbert.py

## Rebuilding the dataset from GitHub (optional)

The release already contains the processed data. To collect new data, put a GitHub token in
a `.env` file at the root (`GITHUB_TOKEN=...`) and run the commands below. Note that fetching 100 repos worth of data can take ~3 hours.

    python src/fetch_issues.py
    python src/filtering/filter_issues.py
    python src/training/split_data.py
    python src/cleaning/clean_issues.py

The gold set is labeled following `docs/LABELING_GUIDE.md`, either by hand with `label_gold.py`
(a terminal tool, one key press per issue) or by giving the guide and `data/gold/gold_to_label.jsonl`
to an LLM. Either way, the labels go in `data/gold/labels_<annotator>.csv` with `id` and `label` columns.

    python src/fetch_issues.py --repos configs/gold-set-repos.txt --out data/gold/raw
    python src/gold/sample_gold.py
    python src/gold/label_gold.py --annotator human  # writes data/gold/labels_human.csv
