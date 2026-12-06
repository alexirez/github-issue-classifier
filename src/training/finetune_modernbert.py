"""Download ModernBERT-base from Hugging Face, then fine-tune it with the SAME code and protocol
as the MiniLM run (src/training/finetune_encoder.py). Only the encoder and a few settings change.

python src/training/finetune_modernbert.py [--max-minutes 60] [--lr 3e-5] [--batch-size 16] ...

The download (~600 MB) happens once and is cached in ~/.cache/huggingface. Any option of
finetune_encoder.py can be passed and overrides the defaults below. Results go to
data/results/ft_ModernBERT-base_<text-field>/ and weights to data/models/ft_ModernBERT-base_<text-field>/.

Defaults differ from the MiniLM run because the model is ~7x larger: batch size 16 (to fit 8 GB of
GPU memory), learning rate 3e-5, at most 5 epochs and a 60-minute training budget.
If you run out of GPU memory, pass --batch-size 8.
"""

import sys

from huggingface_hub import snapshot_download

import finetune_encoder

MODEL = "answerdotai/ModernBERT-base"
DEFAULTS = {
    "--model": MODEL,
    "--lr": "3e-5",
    "--batch-size": "16",
    "--max-epochs": "8",
    "--patience": "2",
}


def main():
    given = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
    for flag, value in DEFAULTS.items():
        if flag not in given:
            sys.argv += [flag, value]
    print(f"Fetching {MODEL} (cached after the first run) ...")
    snapshot_download(MODEL)
    finetune_encoder.main()


if __name__ == "__main__":
    main()