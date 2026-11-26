"""Plot mean whole-batch replay for each successive pair of fine time windows."""

import csv
from collections import defaultdict
from math import nan
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "artifact/revision/temporal_results/transitions.csv"
NETWORKS = {
    "CollegeMsg.txt.gz": "CollegeMsg",
    "email-Eu-core-temporal.txt.gz": "Email-Eu",
    "sx-mathoverflow-a2q.txt.gz": "MathOverflow",
}
TRANSITIONS = list(range(1, 8))


def transition_means():
    groups = defaultdict(dict)
    with SOURCE.open(newline="", encoding="utf-8") as table:
        for row in csv.DictReader(table):
            if int(row["k"]) != 2 or int(row["windows"]) != 8:
                continue
            dataset = row["dataset"]
            step = int(row["transition"])
            if step in groups[dataset]:
                raise ValueError(f"Duplicate transition {step} in {dataset}")
            groups[dataset][step] = row
    if groups.keys() != NETWORKS.keys():
        raise ValueError("Expected transitions for each of the three networks")
    for dataset, rows in groups.items():
        if sorted(rows) != TRANSITIONS:
            raise ValueError(f"Missing transition record in {dataset}")
        for row in rows.values():
            if int(row["eligible"]) == 0:
                if row["mean_max_copy"] or row["mean_free_copy"]:
                    raise ValueError(f"Empty transition with reported means in {dataset}")
            else:
                ceiling, free = (float(row[k]) for k in ("mean_max_copy", "mean_free_copy"))
                if not 0.00032 < free <= ceiling < 0.36:
                    raise ValueError("Check the shared log-axis limits against the new observations")
    return groups


def main():
    groups = transition_means()
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
        "text.color": "#252a2e", "axes.labelcolor": "#252a2e",
        "xtick.labelsize": 7.4, "ytick.labelsize": 7.4,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(156 / 25.4, 68 / 25.4), sharey=True)
        fig.subplots_adjust(left=0.115, right=0.986, bottom=0.215, top=0.735, wspace=0.16)
        handles = []
        for ax, (dataset, name) in zip(axes, NETWORKS.items()):
            rows = groups[dataset]
            ax.set_title(name, fontsize=8.7, fontweight="bold", pad=7)
            counts = [int(rows[t]["eligible"]) for t in TRANSITIONS]
            ceiling = [100 * float(rows[t]["mean_max_copy"]) if n else nan
                       for t, n in zip(TRANSITIONS, counts)]
            free = [100 * float(rows[t]["mean_free_copy"]) if n else nan
                    for t, n in zip(TRANSITIONS, counts)]
            if name == "Email-Eu":
                if [t for t, n in zip(TRANSITIONS, counts) if n == 0] != [5, 6, 7]:
                    raise ValueError("Check the annotation of empty Email-Eu windows")
                ax.axvspan(4.57, 7.28, color="#f0f1f2", zorder=0)
                ax.text(5.94, 0.52, "No eligible\nvertices",
                        ha="center", va="center", transform=ax.get_xaxis_transform(),
                        color="#44494d", fontsize=7.4, linespacing=1.3,
                        bbox={"facecolor": "#f0f1f2", "edgecolor": "none", "pad": 1.1})
            upper, = ax.plot(TRANSITIONS, ceiling, color="#0072A8", lw=1.25, marker="o",
                             ms=4.1, markeredgewidth=0.8, markerfacecolor="white",
                             label=r"Maximum feasible replay ($p_{\max}$)")
            lower, = ax.plot(TRANSITIONS, free, color="#A94700", lw=1.15, linestyle="--",
                             marker="s", ms=3.5, markeredgewidth=0.7,
                             label=r"Replay at minimum variance ($p_{\mathrm{free}}$)")
            handles = [upper, lower]
            ax.set_xlim(0.72, 7.28)
            ax.set_xticks(TRANSITIONS)
            ax.set_yscale("log")
            ax.set_ylim(0.032, 36)
            ax.set_yticks([0.05, 0.1, 0.3, 1, 3, 10, 30], ["0.05", "0.1", "0.3", "1", "3", "10", "30"])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis="y", color="#dce0e3", linewidth=0.5)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            for side in ("bottom", "left"):
                ax.spines[side].set_color("#8c9499")
                ax.spines[side].set_linewidth(0.55)
            ax.tick_params(colors="#363c40", length=2.4, width=0.55, pad=3)
        axes[0].set_ylabel("Mean replay probability (%)", labelpad=3.5)
        fig.text(0.56, 0.044, "Transition between successive windows", ha="center")
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.993),
                   ncol=2, frameon=False, handlelength=2.4, columnspacing=2, fontsize=7.8)
        fig.savefig(HERE / "temporal-updates.pdf", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
