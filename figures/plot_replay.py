"""Rebuild the paper's 156 mm vector figure from the endpoint census."""

from pathlib import Path
from runpy import run_path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


FIGURES = Path(__file__).resolve().parent
WIDTH, HEIGHT = 156, 83  # millimeters at the article's natural inclusion size
INK = "#1f2328"
SERIES = [
    ("Ceiling", "s", "#252525"),
    ("Free (log-bin)", "o", "#0072A8"),
    ("Free (capped)", "^", "#A64600"),
]


def main():
    results = FIGURES.parent / "artifact" / "results"
    summaries = run_path(str(results / "plot_results.py"))["summarize"]()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    })
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))

    def axes(x, y, w, h):
        return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])

    def label(x, y, value, **kwargs):
        fig.text(x / WIDTH, y / HEIGHT, value, va="center", **kwargs)

    table = axes(0.5, 12, 86, 50)
    plot = axes(90, 12, 62.5, 50)
    label(0.5, 79, "A   Share of eligible vertices", size=9.1, weight="bold")
    label(90, 79, "B   Mean replay probability", size=9.1, weight="bold")

    table.set_xlim(0, 86)
    table.set_axis_off()
    # Groups retain a common vertical coordinate across both panels.
    for ax in (table, plot):
        ax.set_ylim(9.5, -0.55)
        for y in [2.7, 6.1]:
            ax.axhline(y, lw=0.45, color="#aab1b6", zorder=0)
    columns = [0.2, 24.0, 34.8, 50.4, 65.0, 79.5]
    label(72.75, 71.2, "Full ceiling attainable", size=7.6, ha="center")
    fig.add_artist(Line2D([59.2 / WIDTH, 86.2 / WIDTH], [68.6 / HEIGHT] * 2,
                          transform=fig.transFigure, lw=0.5, color="#8a9398"))
    for col, title in enumerate(["Network", "k", "Eligible", "Feasible", "Log-bin", "Capped"]):
        label(0.5 + columns[col], 65.6, title, size=7.7, weight="medium",
              ha="left" if col == 0 else "center")

    for i, (name, k, n, counts, probabilities) in enumerate(summaries):
        y = i + 0.4 * (i // 3)
        entries = [name if i % 3 == 0 else "", str(k), f"{n:,}"]
        entries.extend(f"{100 * count / n:.1f}%" for count in counts)
        for col, value in enumerate(entries):
            table.text(columns[col], y, value, ha="left" if col == 0 else "center",
                       va="center", fontsize=7.8, weight="medium" if col == 0 else "normal")
        plot.hlines(y, min(probabilities), max(probabilities),
                    lw=0.75, color="#a9afb3", zorder=1)
        for (_, marker, color), p, offset in zip(SERIES, probabilities, (0, -0.19, 0.19)):
            plot.plot(p, y + offset, linestyle="none", marker=marker, ms=4.1,
                      color=color, markeredgecolor="white", markeredgewidth=0.35)

    plot.set_xscale("log")
    plot.set_xlim(8e-19, 1.2)
    plot.set_xticks([1e-18, 1e-12, 1e-6, 1],
                    labels=["1e−18", "1e−12", "1e−6", "1"])
    plot.xaxis.set_minor_locator(NullLocator())
    plot.set_yticks([])
    plot.grid(axis="x", color="#dce0e3", lw=0.45)
    plot.set_axisbelow(True)
    plot.spines[["top", "left", "right"]].set_visible(False)
    plot.spines["bottom"].set_color("#899399")
    plot.spines["bottom"].set_linewidth(0.5)
    plot.tick_params(axis="x", labelsize=7.7, length=2.3, width=0.5, pad=2)
    plot.set_xlabel("Probability per paired draw (log scale)", size=7.7, labelpad=2.5)
    handles = [Line2D([], [], marker=m, color=c, ms=4.2, lw=0, label=l)
               for l, m, c in SERIES]
    fig.legend(handles=handles, loc="center left",
               bbox_to_anchor=(89.7 / WIDTH, 69.7 / HEIGHT), ncol=3,
               frameon=False, borderaxespad=0, borderpad=0, columnspacing=0.52,
               handlelength=0.55, handletextpad=0.28, fontsize=7.15)
    fig.savefig(FIGURES / "replay-frontier.pdf", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
