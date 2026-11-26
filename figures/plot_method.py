"""Draw and verify the two exact examples in the theory section (156 mm PDFs)."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, permutations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


HERE = Path(__file__).resolve().parent
WIDTH = 156
INK = "#20282e"
MUTED = "#50616c"
GRID = "#b9c3c9"
BLUE = "#006592"
LIGHT = "#e3eff5"
ORANGE = "#a34611"


def page(height):
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4))
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, height))
    canvas.set_axis_off()
    return fig, canvas


def label(ax, x, y, value, **kwargs):
    ax.text(x, y, value, va="center", clip_on=False, **kwargs)


def exact_frontier(old, new, score, floors):
    # The vertices of the 3x3 uniform transport polytope are permutations.
    # A single linear replay constraint can add vertices on polytope edges.
    # Enumerating every two-vertex mixture includes all such optima.
    vertices = []
    n = len(old)
    for pairing in permutations(new):
        diff = [score[y] - score[x] for x, y in zip(old, pairing)]
        mean = F(sum(diff), n)
        var = sum((d - mean) ** 2 for d in diff) / n
        ident = F(sum(x == y for x, y in zip(old, pairing)), n)
        vertices.append((ident, var))
    result = []
    for r in floors:
        options = [v for p, v in vertices if p >= r]
        for p, v in vertices:
            for q, w in vertices:
                if p < r < q:
                    mix = (r - p) / (q - p)
                    options.append((1 - mix) * v + mix * w)
        result.append(min(options))
    return result


def counterexample():
    fig, canvas = page(72)
    old = ("a", "b", "c")
    left = {"a": 0, "b": 1, "c": 2}
    cases = [
        ("A   Shared ID has score 0", ("a", "d", "e"), {"d": 2, "e": 3}, "a", BLUE),
        ("B   Shared ID has score 2", ("d", "c", "e"), {"d": 0, "e": 3}, "c", ORANGE),
    ]
    floors = [F(j, 60) for j in range(21)]
    curves = []
    for idx, (title, new, added, shared, accent) in enumerate(cases):
        xbase = 0.8 + 45 * idx
        x1, x2 = xbase + 13, xbase + 30
        label(canvas, xbase, 68, title, size=8.3, weight="bold")
        label(canvas, x1 - 2, 58, "Old", ha="right", size=7.5, color=MUTED)
        label(canvas, x2 + 2, 58, "New", size=7.5, color=MUTED)
        score = dict(left, **added)
        def y(vertex):
            return 20 + 10 * score[vertex]
        for a, b in zip(old, new):
            same = a == b
            canvas.plot([x1, x2], [y(a), y(b)], color=accent if same else MUTED,
                        lw=1.65 if same else 1.1, zorder=1)
        if old.index(shared) != new.index(shared):
            canvas.plot([x1, x2], [y(shared)] * 2, color=accent,
                        lw=.95, ls=(0, (2, 1.5)), zorder=0)
        for x, vertices, side in ((x1, old, -1), (x2, new, 1)):
            for v in vertices:
                common = v == shared
                color = accent if common else MUTED
                canvas.plot(x, y(v), marker="D" if common else "o",
                            ms=4.2 if common else 3.4, mfc=color, mec=color, zorder=2)
                label(canvas, x + side * 2.1, y(v), f"{v} ({score[v]})",
                      size=7.5, ha="right" if side < 0 else "left",
                      color=color if common else INK, weight="bold" if common else "normal")
        curve = exact_frontier(old, new, score, floors)
        assert curve == [F(2, 9) + (2 * r if idx else 0) for r in floors]
        curves.append(curve)
    label(canvas, 98, 68, "C   Minimum variance", size=8.3, weight="bold")
    chart = fig.add_axes([104 / WIDTH, 20 / 72, 47 / WIDTH, 37 / 72])
    for values, colour, marker in zip(curves, (BLUE, ORANGE), ("o", "s")):
        chart.plot(list(map(float, floors)), list(map(float, values)), color=colour,
                   lw=1.6, marker=marker, markevery=[-1], ms=3.9, clip_on=False)
    chart.set_xlim(0, 1 / 3 + .009)
    chart.set_ylim(.12, .99)
    chart.set_xticks([0, 1 / 6, 1 / 3], ["0", "1/6", "1/3"])
    chart.set_yticks([2 / 9, 5 / 9, 8 / 9], ["2/9", "5/9", "8/9"])
    chart.tick_params(length=2.4, width=.55, labelsize=7.4, pad=2)
    chart.spines[["top", "right"]].set_visible(False)
    chart.spines[["bottom", "left"]].set_color(MUTED)
    chart.spines[["bottom", "left"]].set_linewidth(.65)
    chart.grid(axis="y", lw=.45, color="#d6dce0")
    chart.set_axisbelow(True)
    chart.set_xlabel("Required replay probability", fontsize=7.5, labelpad=1.5)
    chart.text(.249, .81, "B", color=ORANGE, weight="bold", fontsize=7.5)
    chart.text(.249, .255, "A", color=BLUE, weight="bold", fontsize=7.5)
    label(canvas, 1, 8, "Labels give vertex ID (score). Diamonds mark the shared ID.", size=7.35)
    label(canvas, 1, 3.3, "Solid links pair equal quantiles. The dashed link requires a different pairing.", size=7.35)
    fig.savefig(HERE / "method-shared-id.pdf")
    plt.close(fig)


def lifting_example():
    a, b = tuple("uvxz"), tuple("uvy")
    f = {"u": 0, "v": 1, "x": 1, "z": 2, "y": 1}
    old = list(combinations(a, 2))
    new = list(combinations(b, 2))
    shared = [u for u in old if u in new]
    def score(pair):
        return sum(f[v] for v in pair)
    ha, hb, hc = [Counter(map(score, group)) for group in (old, new, shared)]
    old.sort(key=lambda u: (score(u), u))
    new.sort(key=lambda u: (score(u), u))
    # Integer quantile flow on the common 18-unit scale.
    denominator = len(old) * len(new)
    alloc = Counter(zip(sorted(score(u) for u in old for _ in new),
                        sorted(score(v) for v in new for _ in old)))
    reserved = {s: min(alloc[s, s], n * min(len(old), len(new))) for s, n in hc.items()}
    residual_old = {u: F(len(new)) - (F(reserved[score(u)], hc[score(u)]) if u in shared else 0)
                    for u in old}
    residual_new = {v: F(len(old)) - (F(reserved[score(v)], hc[score(v)]) if v in shared else 0)
                    for v in new}
    joint = {}
    for u in old:
        for v in new:
            s, t = score(u), score(v)
            tag = reserved.get(s, 0) if s == t else 0
            q = alloc[s, t] - tag
            ar = ha[s] * len(new) - reserved.get(s, 0)
            br = hb[t] * len(old) - reserved.get(t, 0)
            mass = q * residual_old[u] * residual_new[v] / (ar * br) if ar and br else 0
            joint[u, v] = mass + (F(tag, hc[s]) if u == v else 0)
    assert denominator == 18 and reserved == {1: 3}
    assert all(sum(joint[u, v] for v in new) == 3 for u in old)
    assert all(sum(joint[u, v] for u in old) == 6 for v in new)
    assert sum(m for (u, v), m in joint.items() if u == v) == 3
    assert all(sum(m for (u, v), m in joint.items() if (score(u), score(v)) == (s, t))
               == alloc[s, t] for s in ha for t in hb)
    assert all(m == int(m) for m in joint.values())

    fig, ax = page(83)
    for x, title in [(1, "A   Subset counts"), (50, "B   Score transport"), (102, "C   Labeled transport")]:
        label(ax, x, 79, title, weight="bold", size=8.6)
    label(ax, 1, 73, "Fanout 2. Old A = {u, v, x, z}, new B = {u, v, y}, shared C = {u, v}.", size=7.65)
    label(ax, 1, 68.3, "Vertex scores are 0 for u, 1 for v, x and y, and 2 for z.", size=7.65)
    ax.plot([1, 155], [64.5, 64.5], color=GRID, lw=.55)
    for x, txt in zip([4.5, 15, 26, 38], ["Sum", r"$H_A$", r"$H_B$", r"$H_C$"]):
        label(ax, x, 54, txt, ha="center", weight="bold")
    for r, s in enumerate(sorted(ha)):
        for x, val in zip([4.5, 15, 26, 38], [s, ha[s], hb[s], hc[s]]):
            label(ax, x, 47 - r * 8, str(val), ha="center")
    label(ax, 1, 16, "Only uv can replay.", weight="bold", size=7.6)
    label(ax, 1, 11, "Its old mass is 3/18.", size=7.55)
    label(ax, 1, 6.3, "Its new mass is 6/18.", size=7.55)

    def cell(x, y, width, height, value, tag=0):
        def rect(x0, w, colour):
            ax.add_patch(Rectangle((x0, y-height/2), w, height, facecolor=colour,
                                   edgecolor="white", linewidth=.65))
        if tag:
            w0 = width * tag / value
            rect(x, w0, BLUE)
            label(ax, x + w0/2, y, str(tag), ha="center", color="white", weight="bold")
            if tag == value:
                return
            rect(x+w0, width-w0, LIGHT)
            label(ax, x + (width+w0)/2, y, str(value-tag), ha="center")
            return
        rect(x, width, LIGHT if value else "#f5f5f5")
        label(ax, x+width/2, y, str(value), ha="center", color=INK if value else "#69737a")

    label(ax, 77, 59, "New score sum", ha="center", size=7.65)
    label(ax, 53, 53.5, "Old", ha="center", size=7.6, weight="bold")
    for j, t in enumerate(sorted(hb)):
        label(ax, 65+15*j, 53.5, str(t), ha="center", weight="bold")
    for i, s in enumerate(sorted(ha)):
        y = 46.5 - i * 8
        label(ax, 53, y, str(s), ha="center")
        for j, t in enumerate(sorted(hb)):
            cell(57.5+15*j, y, 15, 8, alloc[s,t], reserved.get(s,0) if s == t else 0)

    label(ax, 132, 59, "New batch", ha="center", size=7.65)
    label(ax, 106, 53.5, "Old", ha="center", size=7.6, weight="bold")
    for j, v in enumerate(new):
        label(ax, 120+j*13, 53.5, "".join(v), ha="center", weight="bold")
    for i, u in enumerate(old):
        y = 47.1-i*5.8
        label(ax, 106, y, "".join(u), ha="center")
        for j, v in enumerate(new):
            m = int(joint[u,v])
            cell(113.5+j*13, y, 13, 5.8, m, m if u == v else 0)
    label(ax, 50, 16, "Mass unit = 1/18", size=7.6, weight="bold")
    for x, title, colour in [(50, "Identical IDs", BLUE), (77, "Other flow", LIGHT)]:
        ax.add_patch(Rectangle((x, 8.8), 3.6, 3.6, edgecolor=GRID, lw=.4, facecolor=colour))
        label(ax, x + 4.9, 10.6, title, size=7.3)
    fig.savefig(HERE / "method-score-lift.pdf")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    counterexample()
    lifting_example()
