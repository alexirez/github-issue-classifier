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
0.519 on 150 issues from 20 unseen repositories, and it is also the cheapest technique to deploy.
Larger and fine-tuned models did not improve results, likely because they fit the maintainers' noisy labeling 
conventions instead of the issue content.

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
- [docs/RESULTS.md](docs/RESULTS.md): all results and tables in more detail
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

- Run all commands from the repo root.
- The first run downloads MiniLM and ModernBERT from Hugging Face (about 700 MB)

> [!NOTE]
> **Make sure `data-v1.0.zip` from Releases was extracted** to make this faster. Otherwise, you'd have to train the models, run the tests, and generate the graphs yourself. The zip contains the cached embeddings, results, the gold set (required for some scripts to run), and all processed issues data to save you many hours.

### Compare all results at once (fastest)

If you have the data extracted, this will run relatively quickly (20 minutes) since cached embeddings are included in the zip to avoid re-encoding.

    python src/gold/evaluate_gold.py

Prints every model's accuracy and macro-F1 on the gold set, ranked best first, with 95%
intervals and the paired difference to TF-IDF on cleaned text. Must have the `data/` folder populated.

This route skips retraining to save you 2+ hours and shows almost all results. Everything after this is optional if you want to view in more depth.

### Fetch data (optional)
Add a github token in the .env (GITHUB_TOKEN=) for higher hourly limits, then run:

    python src/fetch_issues.py

Note that fetching new data means the results of the experiment will differ. You also must specify the repos to fetch issues from in `configs/repos.txt`.

### Data cleaning, analysis and train-test splitting (optional)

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

    python src/training/split_data.py
    python src/visualization/make_figures.py   # builds every figure into docs/visuals/

### Rebuild the gold set (optional)

The gold set is already in the data zip, but if you wanted to rebuild it, this repo has a dedicated tool to speed up the process. A person would follow `docs/LABELING_GUIDE.md`, either by hand with `label_gold.py` (a script to view and label issues quickly in the terminal) or by giving the guide and `data/gold/gold_to_label.jsonl` to an LLM. Labels go in `data/gold/labels_<annotator>.csv` with `id` and `label` columns.

    python src/fetch_issues.py --repos configs/gold-set-repos.txt --out data/gold/raw
    python src/gold/sample_gold.py
    python src/gold/label_gold.py --annotator human
