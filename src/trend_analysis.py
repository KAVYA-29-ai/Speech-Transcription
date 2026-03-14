"""
Part 3 — Trend Analysis
========================
Reads annotation data → computes per-child word count trends and new
vocabulary week-on-week → saves charts to data/plots/
"""

import json, re
from pathlib import Path
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

ANNOTATION_DIR = Path("data/annotations")
PLOT_DIR       = Path("data/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

COLORS = ["#4C9BE8", "#E85D5D", "#5DBF7A", "#F5A623", "#9B59B6"]
WEEKS  = [1, 2, 3, 4]


# ── Load data ─────────────────────────────────────────────────────────────────
def load_annotations():
    path = ANNOTATION_DIR / "annotations.json"
    if not path.exists():
        raise FileNotFoundError("Run simulate_data.py (or annotator.py) first.")
    return json.loads(path.read_text(encoding="utf-8"))


def tokenize(text: str):
    tokens = re.findall(r"[\w\u0900-\u097F]+", text, re.UNICODE)
    return [t.lower() for t in tokens if t]


# ── Aggregate per child per week ──────────────────────────────────────────────
def aggregate(annotations):
    data = defaultdict(lambda: defaultdict(lambda: {"word_count": 0, "words": set()}))
    for ann in annotations:
        child  = ann["child"]
        week   = ann["week"]
        tokens = tokenize(ann["corrected_text"])
        data[child][week]["word_count"] += len(tokens)
        data[child][week]["words"].update(tokens)
    return data


def new_words_per_week(child_data):
    """Returns dict: week -> set of words that are NEW vs all previous weeks."""
    seen   = set()
    result = {}
    for w in WEEKS:
        current     = child_data.get(w, {}).get("words", set())
        result[w]   = current - seen
        seen.update(current)
    return result


# ── Plot 1: Word count trend (all children, one chart) ────────────────────────
def plot_word_count(data, children):
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, child in enumerate(children):
        counts = [data[child].get(w, {}).get("word_count", 0) for w in WEEKS]
        ax.plot(WEEKS, counts, marker="o", linewidth=2.5,
                color=COLORS[i], label=child, zorder=3)
        for w, c in zip(WEEKS, counts):
            ax.annotate(str(c), (w, c), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9,
                        color=COLORS[i], fontweight="bold")

    ax.set_title("Word Count Trend per Child (Weeks 1–4)", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Week", fontsize=12)
    ax.set_ylabel("Total Words", fontsize=12)
    ax.set_xticks(WEEKS)
    ax.set_xticklabels([f"Week {w}" for w in WEEKS])
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_ylim(0, max(
        data[c].get(w, {}).get("word_count", 0)
        for c in children for w in WEEKS) * 1.25)

    fig.tight_layout()
    out = PLOT_DIR / "word_count_trend.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 2: New unique words per week (grouped bar) ───────────────────────────
def plot_new_words(data, children):
    fig, ax = plt.subplots(figsize=(10, 5))
    n     = len(children)
    width = 0.14
    x     = np.array(WEEKS, dtype=float)

    for i, child in enumerate(children):
        nw     = new_words_per_week(data[child])
        counts = [len(nw.get(w, set())) for w in WEEKS]
        offset = (i - n/2 + 0.5) * width
        bars   = ax.bar(x + offset, counts, width, label=child,
                        color=COLORS[i], alpha=0.85, zorder=3)
        for bar, c in zip(bars, counts):
            if c > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                        str(c), ha="center", va="bottom", fontsize=8,
                        color=COLORS[i], fontweight="bold")

    ax.set_title("New Unique Words Introduced Each Week", fontsize=15, fontweight="bold", pad=14)
    ax.set_xlabel("Week", fontsize=12)
    ax.set_ylabel("New Unique Words", fontsize=12)
    ax.set_xticks(WEEKS)
    ax.set_xticklabels([f"Week {w}" for w in WEEKS])
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", framealpha=0.9)

    fig.tight_layout()
    out = PLOT_DIR / "new_words_per_week.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Plot 3: Individual child subplots ─────────────────────────────────────────
def plot_individual(data, children):
    fig, axes = plt.subplots(1, len(children), figsize=(16, 4), sharey=False)
    fig.suptitle("Per-Child Word Count & New Vocabulary", fontsize=13, fontweight="bold")

    for i, (child, ax) in enumerate(zip(children, axes)):
        counts = [data[child].get(w, {}).get("word_count", 0) for w in WEEKS]
        nw     = new_words_per_week(data[child])
        new_c  = [len(nw.get(w, set())) for w in WEEKS]

        ax.bar(WEEKS, counts, color=COLORS[i], alpha=0.3, zorder=2, label="Total words")
        ax.plot(WEEKS, counts, marker="o", color=COLORS[i], linewidth=2, zorder=3)
        ax2 = ax.twinx()
        ax2.plot(WEEKS, new_c, marker="s", color=COLORS[i], linewidth=1.5,
                 linestyle="--", zorder=3, label="New words")
        ax2.set_ylabel("New words", fontsize=8, color=COLORS[i])
        ax2.tick_params(axis="y", labelcolor=COLORS[i], labelsize=7)

        ax.set_title(child, fontsize=11, fontweight="bold", color=COLORS[i])
        ax.set_xticks(WEEKS)
        ax.set_xticklabels([f"W{w}" for w in WEEKS])
        ax.set_ylabel("Total words" if i == 0 else "")
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    out = PLOT_DIR / "individual_trends.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ── Text report ───────────────────────────────────────────────────────────────
def print_report(data, children):
    print("\n" + "="*60)
    print("  TREND ANALYSIS REPORT")
    print("="*60)
    for child in children:
        print(f"\n  {child}")
        print(f"  {'Week':<8} {'Total Words':<14} New Words")
        print(f"  {'-'*40}")
        nw = new_words_per_week(data[child])
        for w in WEEKS:
            wc  = data[child].get(w, {}).get("word_count", 0)
            new = sorted(nw.get(w, set()))
            print(f"  Week {w}   {wc:<14} {', '.join(new[:5])}{'...' if len(new)>5 else ''}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading annotations ...")
    annotations = load_annotations()
    data        = aggregate(annotations)
    children    = sorted(data.keys())

    print(f"Found {len(children)} children, {len(annotations)} clips.\n")
    print_report(data, children)

    print("Generating plots ...")
    plot_word_count(data, children)
    plot_new_words(data, children)
    plot_individual(data, children)
    print("\nAll plots saved to data/plots/")
    