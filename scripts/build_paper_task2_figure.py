"""Create the paper's per-word Task 2 F1-difference figure from saved metrics."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/paper_word_metrics.csv"
OUTPUT = ROOT / "reports/task2_word_deltas.pdf"


def main() -> None:
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    words = [row["word"] for row in rows]
    xl = [float(row["task2_xl_delta_vs_all_positive"]) for row in rows]
    qwen = [float(row["task2_qwen_delta_vs_all_positive"]) for row in rows]
    positions = list(range(len(words)))

    plt.rcParams.update({"font.family": "serif", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.16, top=0.84)
    height = 0.34
    ax.barh([p - height / 2 for p in positions], xl, height=height,
            color="#527A9B", label="XL-LEXEME")
    ax.barh([p + height / 2 for p in positions], qwen, height=height,
            color="#D17A45", label="Qwen3-32B")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_yticks(positions, words)
    ax.invert_yaxis()
    ax.set_xlim(-0.40, 0.51)
    ax.set_xlabel("Positive-class F1 difference from all-positive")
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 0.99), ncol=2)
    fig.savefig(OUTPUT, bbox_inches="tight")
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
