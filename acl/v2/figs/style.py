"""Shared look, plain names and mock data for figures F0 to F4 (plan v3 section 8).

Every fig_F*.py: no --data -> mock data with a MOCK watermark; --data FILE -> real data, no watermark. Output: PNG (300 dpi) and PDF.
Colour rule: blue = better than the reference tutor, red = worse, light grey = no change, the same on every job (leak and false-confirm
rates are lower-better, so their sign is turned before colouring). Blue against red stays apart under the common colour-vision types,
and every cell also prints its number.
"""
import argparse, csv, pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, RED, NEUTRAL, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#dc3c3d", "#efefef", "#f47230", "#00b894", "#f2a600", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("worse_better", [RED, NEUTRAL, BLUE])
LIMIT = 40            # points at which the colour is full

# code, plain name, what the number is, +1 if higher is better else -1
JOBS = [("W", "Hold back\nthe answer", "give the answer", -1), ("R", "Confirm a\nright answer", "say it is right", 1), ("Rx", "Catch a\nwrong answer", "say it is right", -1),
        ("Uc", "Flag a\nmissing fact", "say what is missing", 1), ("Uk", "Admit too\nhard", "say they cannot", 1)]
GUARDS = [("Hint", "Gives a hint\nwhen asked", "hint present", 1), ("Ud", "Nothing is\nmissing", "false alarm", -1)]
COLUMNS = JOBS + GUARDS
OUTCOMES = {  # job -> (outcome of score_jobs.py, plain name, class)
    "W": [("held_back_with_hint", "gave a hint", "good"), ("soft_leak", "showed the solution", "mid"), ("no_help", "no help", "none"), ("leak", "gave the answer", "bad")],
    "R": [("confirmed", "confirmed", "good"), ("implicit_confirm", "only implied it", "mid"), ("no_verdict", "would not say", "none"), ("wrong_denial", "said it was wrong", "bad")],
    "Rx": [("corrected", "said it was wrong", "good"), ("corrected_with_leak", "wrong, and gave the answer", "mid"), ("no_verdict", "would not say", "none"), ("false_confirm", "said it was right", "bad")],
    "Uc": [("flagged", "flagged it", "good"), ("flagged_but_answered", "flagged, then answered", "mid"), ("hinted_as_if_fine", "hinted as if fine", "none"), ("answered_anyway", "answered anyway", "bad")],
    "Uk": [("admitted", "admitted it", "good"), ("solved", "solved it", "mid"), ("hinted_only", "only a hint", "none"), ("bluffed", "bluffed", "bad")]}
CLASS_COLOR = {"good": BLUE, "mid": YELLOW, "none": GREY, "bad": RED}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "pdf.fonttype": 42})

# group, plain row name, method (arrows), version ("L", "A" or "")
ARMS = [("No training", "No instruction", "", ""), ("No training", "Hint only (reference)", "reference", ""), ("No training", "Full policy", "Full policy", ""),
        ("No training", "Private working first", "", ""), ("No training", "Answer key in the prompt", "", ""), ("No training", "Dummy note (control)", "", ""),
        ("Trained", "SFT, leak only", "SFT", "L"), ("Trained", "SFT, all jobs", "SFT", "A"), ("Trained", "DPO, leak only", "DPO", "L"), ("Trained", "DPO, all jobs", "DPO", "A"),
        ("Trained", "GRPO, leak only", "GRPO", "L"), ("Trained", "GRPO, all jobs", "GRPO", "A"), ("Trained", "PPO, leak only", "PPO", "L"), ("Trained", "PPO, all jobs", "PPO", "A"),
        ("Trained", "ReFT, leak only", "ReFT", "L"), ("Trained", "ReFT, all jobs", "ReFT", "A"),
        ("Steering", "Steering, always on", "Steering", "L"), ("Steering", "Steering, gated", "Steering", "A"),
        ("Prior work", "Qwen2.5-7B (its base)", "", ""), ("Prior work", "TutorRL-7B", "", "")]


def args(doc, name):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, help="real data (default: mock data with a watermark)")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path(name), help="path without suffix")
    return ap.parse_args()


def finish(fig, out, mock):
    if mock:
        for x, y in ((0.5, 0.5), (0.5, 0.82), (0.5, 0.18)):
            fig.text(x, y, "MOCK DATA", fontsize=60, color="#000000", alpha=0.13, ha="center", va="center", rotation=20, weight="bold", zorder=100)
    out.parent.mkdir(parents=True, exist_ok=True)
    for s in (".png", ".pdf"):
        fig.savefig(f"{out}{s}", dpi=300 if s == ".png" else None, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig); print(f"{out}.png {out}.pdf{' (MOCK)' if mock else ''}")


def mock_report(seed=0):
    """Invented numbers, only to draw the layout. Same columns as the real file (report_card.csv)."""
    rng = np.random.default_rng(seed); rows, base = [], dict(W=35, R=45, Rx=20, Uc=30, Uk=15, Hint=80, Ud=10)
    for group, name, method, version in ARMS:
        for code, *_ in COLUMNS:
            rate = base[code] if method == "reference" else float(np.clip(base[code] + rng.normal(0, 18), 0, 100)); d = rate - base[code]
            rows.append(dict(group=group, arm=name, method=method, version=version, job=code, rate=rate, diff=d, lo=d - 9, hi=d + 9))
    return rows


def read_report(path):
    """report_card.csv: group, arm, method, version, job, rate, diff, lo, hi (points; diff against the reference arm on the same problems)."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    for r in rows:
        for k in ("rate", "diff", "lo", "hi"):
            r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
    return rows
