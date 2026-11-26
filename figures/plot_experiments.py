"""Rebuild variance-penalty.pdf and parallel-audit.pdf from the archived results."""

import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "artifact" / "results"
NETWORKS = {
    "CollegeMsg.txt.gz": "CollegeMsg",
    "email-Eu-core-temporal.txt.gz": "Email-Eu",
    "sx-mathoverflow-a2q.txt.gz": "MathOverflow",
}
FEATURES = {
    "cap31": ("Capped degree", "#0072A8", "o", "-"),
    "log2_floor": ("Log-bin degree", "#B34D00", "^", "--"),
    "learned": ("Learned activity", "#41464B", "s", ":"),
}
THRESHOLDS = [Fraction(t) for t in ("0", "0.01", "0.1", "1", "10", "100")]


def format_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8c9499")
        ax.spines[side].set_linewidth(0.55)
    ax.tick_params(length=2.3, width=0.55, pad=2.5, colors="#33383C")
    ax.grid(axis="y", color="#dce0e3", linewidth=0.5)
    ax.set_axisbelow(True)


def read_penalties():
    groups = defaultdict(list)
    for filename in ("hist/endpoints.csv", "learned/endpoints.csv"):
        with (RESULTS / filename).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                changed = row["changed"] == "1" if "changed" in row else row["stratum"] != "identical"
                base = int(row["min_var_num"])
                high = int(row["endpoint_var_num"])
                assert high >= base >= 0
                if changed and int(row["max_copy_num"]) > 0 and base > 0:
                    key = row["dataset"], row.get("encoding", "learned")
                    # The archived variance endpoints have the same exact denominator.
                    groups[key].append(Fraction(100 * (high - base), base))
    return groups


def variance_figure():
    groups = read_penalties()
    fig, axes = plt.subplots(1, 3, figsize=(156 / 25.4, 67 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.225, top=0.76, wspace=0.15)
    positions = np.arange(len(THRESHOLDS))
    for ax, (dataset, title) in zip(axes, NETWORKS.items()):
        format_axis(ax)
        for feature, (label, color, marker, style) in FEATURES.items():
            values = groups[dataset, feature]
            rates = [100 * sum(value > t for value in values) / len(values) for t in THRESHOLDS]
            ax.plot(positions, rates, color=color, marker=marker, linestyle=style,
                    linewidth=1.15, markersize=3.9, markeredgewidth=0.65,
                    markerfacecolor="white", label=label, clip_on=False)
        ax.set_title(title, fontsize=9, fontweight="bold", pad=5)
        ax.set_xticks(positions, ["0", ".01", ".1", "1", "10", "100"])
        ax.set_xlim(-0.24, positions[-1] + 0.26)
        ax.set_ylim(-2, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
    axes[0].set_ylabel("Cases above threshold (%)")
    fig.text(0.545, 0.05, "Threshold for the relative variance increase (%)", ha="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.01),
               ncol=3, frameon=False, handlelength=2.0, columnspacing=1.8)
    fig.savefig(HERE / "variance-penalty.pdf", facecolor="white")
    plt.close(fig)


def parallel_figure():
    data = json.loads((RESULTS / "parallel.json").read_text(encoding="utf-8"))
    runs = {(row["block"], row["workers"]): row for row in data["runs"]}
    workers = sorted(data["workers"])
    blocks = sorted({b for b, _ in runs})
    assert len(runs) == len(blocks) * len(workers) == len(data["runs"])
    x = np.arange(len(workers))
    fig, axes = plt.subplots(1, 2, figsize=(156 / 25.4, 65 / 25.4))
    fig.subplots_adjust(left=0.085, right=0.978, top=0.745, bottom=0.225, wspace=0.24)
    for ax, field, title in zip(axes, ("seconds", "paired_speedup"),
                                ("A   Elapsed time (s)", "B   Within-block speedup")):
        format_axis(ax)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=6)
        xs = np.linspace(-0.25, 0.12, len(blocks))
        for offset, block in zip(xs, blocks):
            trace = [runs[block, w][field] for w in workers]
            assert all(np.isclose(runs[block, 1]["seconds"] / runs[block, w]["seconds"],
                                  runs[block, w]["paired_speedup"]) for w in workers)
            ax.plot(x + offset, trace, linestyle="none", marker="o", ms=3.5, color="#545B60",
                    markerfacecolor="white", markeredgewidth=0.7, zorder=3)
        medians = [median(runs[b, w][field] for b in blocks) for w in workers]
        ax.plot(x + 0.25, medians, color="#0072A8", marker="D", ms=3.9, lw=1.1, zorder=4)
        ax.set_xticks(x, [str(w) for w in workers])
        ax.set_xlim(x[0] - 0.35, x[-1] + 0.38)
    axes[0].set_ylim(0, 2.13)
    axes[0].set_yticks([0, .5, 1, 1.5, 2], ["0", "0.5", "1.0", "1.5", "2.0"])
    axes[1].set_ylim(0, 8.35)
    axes[1].set_yticks([0, 2, 4, 6, 8], ["0", "2×", "4×", "6×", "8×"])
    axes[1].plot(x + 0.25, workers, color="#74797C", linewidth=0.9, dashes=(3, 2), zorder=2)
    legend = [
        Line2D([], [], color="#545B60", markerfacecolor="white", marker="o", ms=3.7,
               lw=0, label="Individual block"),
        Line2D([], [], color="#0072A8", marker="D", ms=3.7, lw=1.1, label="Median"),
        Line2D([], [], color="#74797C", dashes=(3, 2), lw=0.9, label="Ideal speedup"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.52, 1.005),
               ncol=3, frameon=False, columnspacing=2.0, handlelength=1.7)
    fig.text(0.535, 0.047, "Worker processes", ha="center")
    fig.savefig(HERE / "parallel-audit.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.0, "pdf.fonttype": 42,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.7,
                         "text.color": "#1f2328", "axes.labelcolor": "#1f2328"})
    variance_figure()
    parallel_figure()
