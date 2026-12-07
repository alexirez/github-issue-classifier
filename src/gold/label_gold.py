"""Terminal tool for blind-labeling the gold sample: one key press per issue.

python src/gold/label_gold.py [--annotator human] [--file data/gold/gold_to_label.jsonl]

Reads   data/gold/gold_to_label.jsonl     (repo, number, title, body: no maintainer labels)
Writes  data/gold/labels_<annotator>.csv  (id, label, seconds, labeled_at), saved after every key press

Keys    1-9  label the issue and move on        u  unclear (excluded from scoring)
        b    go back one issue (relabel it)     n or space  next page of a long issue
        p    previous page                      q or Esc    quit (progress is kept)

You see the raw title and the full body. Long issues split into pages with key legend at the bottom. 
Each issue replaces the previous one on screen, so there is nothing to scroll. Run the same command 
again to resume. "seconds" added for tracking time spent on labeling.
"""

import argparse
import csv
import json
import os
import shutil
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ["bug", "feature", "documentation", "question", "maintenance",
           "security", "performance", "dependency", "other"]
KEYS = {str(i + 1): c for i, c in enumerate(CLASSES)}
KEYS["u"] = "unclear"
FIELDS = ["id", "label", "seconds", "labeled_at"]


def enable_ansi():
    """Turn on ANSI escape codes (screen clearing) in the Windows console. Returns True if available."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
    except Exception:
        return False


def get_key():
    """Read one key press without waiting for Enter."""
    if os.name == "nt":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):          # arrow / function keys send two characters: ignore them
            msvcrt.getwch()
            return ""
        return ch
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def clear_screen(ansi):
    if ansi:
        sys.stdout.write("\033[2J\033[H")
    else:
        os.system("cls" if os.name == "nt" else "clear")


def clean(s):
    """Drop control characters (they could garble the terminal) but keep newlines and tabs."""
    return "".join(ch for ch in (s or "") if ch in "\n\t" or ord(ch) >= 32)


def wrap_text(title, body, width):
    lines = textwrap.wrap("TITLE: " + clean(title).replace("\n", " ").strip(), width,
                          subsequent_indent="       ") or ["TITLE:"]
    lines.append("")
    body = clean(body.replace("\r\n", "\n").replace("\r", "\n"))
    if not body.strip():
        return lines + ["(empty body)"]
    blank = 0
    for raw in body.split("\n"):
        raw = raw.rstrip()
        if not raw.strip():
            blank += 1
            if blank <= 1:                  # collapse runs of blank lines to save screen space
                lines.append("")
            continue
        blank = 0
        lines.extend(textwrap.wrap(raw, width, drop_whitespace=False,
                                   replace_whitespace=False, break_long_words=True) or [""])
    return lines


def legend_lines(width):
    nb = "\u00a0"                           # non-breaking space: a key never separates from its name
    classes = "   ".join(f"{k}:{nb}{c}" for k, c in KEYS.items())
    nav = f"b:{nb}back   n/space:{nb}next{nb}page   p:{nb}prev{nb}page   q:{nb}quit"
    return textwrap.wrap(classes, width) + textwrap.wrap(nav, width)


def draw(issue, i, total, n_done, page, pages, wrapped, body_h, legend, width, current, status, ansi):
    head = f"[{i + 1}/{total}]  done {n_done}  |  {issue['repo']}#{issue['number']}"
    if pages > 1:
        head += f"  |  page {page + 1}/{pages}"
    if current:
        head += f"  |  current label: {current}"
    if status:
        head += f"  |  {status}"
    chunk = wrapped[page * body_h:(page + 1) * body_h]
    chunk += [""] * (body_h - len(chunk))     # pad so the legend always sits at the bottom
    clear_screen(ansi)
    sys.stdout.write("\n".join([head[:width], "-" * width, *chunk, "-" * width, *legend]))
    sys.stdout.flush()


def load_labels(path):
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def save_labels(path, issues, labels):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for it in issues:
            if it["id"] in labels:
                w.writerow(labels[it["id"]])


def next_unlabeled(issues, labels, start):
    for i in list(range(start, len(issues))) + list(range(0, start)):
        if issues[i]["id"] not in labels:
            return i
    return None


def main():
    ap = argparse.ArgumentParser(description="Blind one-key labeling of the gold sample.")
    ap.add_argument("--annotator", default="human")
    ap.add_argument("--file", default="data/gold/gold_to_label.jsonl")
    args = ap.parse_args()

    src = ROOT / args.file
    if not src.exists():
        raise SystemExit(f"{src} not found. Run src/gold/sample_gold.py first.")
    issues = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_path = ROOT / "data" / "gold" / f"labels_{args.annotator}.csv"
    labels = load_labels(out_path)
    ansi = enable_ansi()

    i = next_unlabeled(issues, labels, 0)
    if i is None:
        print(f"All {len(issues)} issues are already labeled in {out_path}.")
        return
    page, status, shown_at = 0, "", time.time()

    while True:
        issue = issues[i]
        cols, rows = shutil.get_terminal_size((100, 30))
        width = max(40, cols - 1)
        legend = legend_lines(width)
        body_h = max(5, rows - 4 - len(legend))
        wrapped = wrap_text(issue["title"], issue["body"], width)
        pages = max(1, -(-len(wrapped) // body_h))
        page = min(page, pages - 1)
        current = labels.get(issue["id"], {}).get("label", "")
        draw(issue, i, len(issues), len(labels), page, pages, wrapped, body_h, legend, width,
             current, status, ansi)
        status = ""

        key = get_key()
        k = key.lower()
        if k in ("q", "\x1b", "\x03"):
            break
        if k in ("n", " "):
            page = min(page + 1, pages - 1)
        elif k == "p":
            page = max(page - 1, 0)
        elif k == "b":
            if i > 0:
                i, page, shown_at = i - 1, 0, time.time()
        elif k in KEYS:
            labels[issue["id"]] = {"id": issue["id"], "label": KEYS[k],
                                   "seconds": round(time.time() - shown_at, 1),
                                   "labeled_at": datetime.now().isoformat(timespec="seconds")}
            try:
                save_labels(out_path, issues, labels)
            except OSError:
                status = "COULD NOT SAVE (is the CSV open in Excel?) - will retry on the next label"
            nxt = next_unlabeled(issues, labels, i + 1)
            if nxt is None:
                break
            i, page, shown_at = nxt, 0, time.time()

    try:
        save_labels(out_path, issues, labels)
    except OSError:
        print("\nWARNING: could not write the labels file. Close it in other programs and re-run.")
    clear_screen(ansi)
    print(f"Labeled {len(labels)} of {len(issues)} issues. Saved to {out_path}")
    if len(labels) == len(issues):
        print("All done. Do not open data/gold/gold_sample.jsonl until you have also finished any other annotator.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()