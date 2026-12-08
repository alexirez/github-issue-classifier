"""Builds every figure in docs/visuals/ from the result files.

python src/visualization/make_figures.py
A figure whose inputs are missing is skipped with a message; the others are still built.
"""

import importlib
import sys

SCRIPTS = ["class_distribution", "macro_f1_compared", "confusion", "per_class_f1",
           "overfitting", "label_agreement"]


def main():
    skipped = []
    for name in SCRIPTS:
        print(f"== {name}")
        try:
            importlib.import_module(name).main()
        except SystemExit as e:
            print(f"   skipped: {e}")
            skipped.append(name)
    print(f"\nDone. {len(SCRIPTS) - len(skipped)} of {len(SCRIPTS)} figures built"
          + (f"; skipped: {', '.join(skipped)}" if skipped else "."))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()