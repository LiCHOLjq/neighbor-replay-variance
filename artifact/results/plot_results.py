"""Redraw figure.png from the all-anchor histogram outputs in this directory."""
from collections import defaultdict
import csv
import json
from math import fsum
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, NullLocator


ROOT = Path(__file__).resolve().parent
DATASETS = {
    "CollegeMsg.txt.gz": "CollegeMsg",
    "email-Eu-core-temporal.txt.gz": "Email-Eu",
    "sx-mathoverflow-a2q.txt.gz": "MathOverflow",
}
ENCODINGS = ("log2_floor", "cap31")
SERIES = (
    ("Ceiling", "s", "#333333"),
    ("Free · log degree", "o", "#0072B2"),
    ("Free · capped degree", "^", "#B74C00"),
)


def summarize():
    metadata = json.loads((ROOT / "hist" / "metadata.json").read_text())
    groups = defaultdict(dict)
    with (ROOT / "hist" / "endpoints.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], int(row["k"]), row["encoding"])
            node = int(row["node"])
            assert node not in groups[key]
            denominator = int(row["mass_den"])
            ceiling = int(row["max_copy_num"])
            free = int(row["free_copy_num"])
            assert 0 <= free <= ceiling <= denominator and denominator > 0
            groups[key][node] = (ceiling, free, denominator)

    summaries = []
    for name, label in DATASETS.items():
        for k in metadata["k"]:
            log, cap = [groups[name, k, encoding] for encoding in ENCODINGS]
            n = len(log)
            assert n == metadata["datasets"][name]["eligible_counts"][str(k)]
            assert log.keys() == cap.keys()
            assert all(log[v][::2] == cap[v][::2] for v in log)
            feasible = sum(ceiling > 0 for ceiling, _, _ in log.values())
            full_free = [
                sum(ceiling > 0 and free == ceiling for ceiling, free, _ in rows.values())
                for rows in (log, cap)
            ]
            probabilities = [
                fsum(values[index] / values[2] for values in rows.values()) / n
                for rows, index in ((log, 0), (log, 1), (cap, 1))
            ]
            if min(probabilities) <= 0:
                raise ValueError("Logarithmic panel requires positive means in these workloads.")
            summaries.append((label, k, n, (feasible, *full_free), probabilities))
    return summaries


def main():
    summaries = summarize()
    fig, (table, prob) = plt.subplots(
        1, 2, figsize=(10.4, 5.35), gridspec_kw={"width_ratios": [1.72, 1]}
    )
    fig.subplots_adjust(left=.045, right=.974, top=.735, bottom=.20, wspace=.08)
    fig.suptitle("When can two graph snapshots reuse the same neighbor sample?",
                 x=.045, y=.97, ha="left", fontsize=16, fontweight="bold")
    fig.text(.045, .90, "Each row includes every source vertex with at least k distinct outgoing neighbors in both windows.",
             fontsize=10, color="#3A4248")
    table.set_title("A   Share of eligible vertices", loc="left", pad=23, fontsize=12, fontweight="bold")
    prob.set_title("B   Mean replay probability", loc="left", pad=23, fontsize=12, fontweight="bold")
    columns = [.00, .271, .36, .519, .727, .933]
    labels = ["Dataset", "k", "Vertices", "Feasible", "Free ceiling\nlog degree", "Free ceiling\ncapped degree"]
    for col, (x, label) in enumerate(zip(columns, labels)):
        table.text(x, -.62, label, ha="left" if col == 0 else "center", va="bottom",
                   fontsize=8.6, fontweight="bold", color="#333B41")
    for ax in (table, prob):
        ax.set_ylim(9.18, -.7)
        for y in [2.65, 6.0]:
            ax.axhline(y, color="#D5DBDE", lw=.8, zorder=0)
    table.set_xlim(-.002, 1.04)
    table.axis("off")
    for i, (dataset, k, n, counts, probabilities) in enumerate(summaries):
        y = i + (i // 3) * .35
        values = [dataset if i % 3 == 0 else "", str(k), f"{n:,}"]
        values.extend(f"{100 * count / n:.1f}%" for count in counts)
        for col, (x, value) in enumerate(zip(columns, values)):
            table.text(x, y, value, ha="left" if col == 0 else "center", va="center",
                       fontsize=9.6, fontweight="bold" if col == 0 else "normal")
        prob.hlines(y, min(probabilities), max(probabilities), color="#B7BEC3", lw=1.05)
        for (label, marker, color), p, offset in zip(SERIES, probabilities, (0, -.14, .14)):
            prob.plot(p, y + offset, marker=marker, markersize=5.5, color=color,
                      linestyle="none", markeredgewidth=.5, markeredgecolor="white")
    prob.set_xscale("log")
    prob.set_xlim(1e-18, 1)
    prob.set_xticks([10. ** e for e in range(-18, 1, 3)])
    prob.xaxis.set_major_formatter(LogFormatterMathtext())
    prob.xaxis.set_minor_locator(NullLocator())
    prob.set_yticks([])
    prob.grid(axis="x", color="#E8ECEE", lw=.65)
    prob.set_axisbelow(True)
    prob.spines[["left", "top", "right"]].set_visible(False)
    prob.spines["bottom"].set_color("#839098")
    prob.tick_params(axis="x", labelsize=8.4, color="#839098")
    prob.set_xlabel("Probability per paired draw (log scale)", fontsize=9.2)
    handles = [Line2D([], [], marker=m, color=c, markersize=5.5, lw=0, label=l) for l,m,c in SERIES]
    prob.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .993),
                borderpad=0, ncol=3, frameon=False, handlelength=.7, columnspacing=.8,
                handletextpad=.28, fontsize=7)
    fig.text(.045, .090, "Feasible reuse requires a positive chance of identical IDs. A free ceiling means this probability can reach its maximum at minimum variance.",
             fontsize=8.3, color="#343D42")
    fig.text(.045, .050, "Probabilities average vertices equally, including zeros. Frozen vertex scores use floor(log₂(1 + old outdegree)) or min(old outdegree, 31).",
             fontsize=8.3, color="#343D42")
    fig.savefig(ROOT / "figure.png", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
