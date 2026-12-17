"""Offline checks of demand sensitivity and the cost of keeping one plan.

Run python -B demand.py. All objectives, differences and ratios are computed
as fractions. Floating point is used only to check the decimal columns of
frontiers.csv and to render the final summaries.
"""
import csv
import json
import math
from fractions import Fraction as F
from pathlib import Path
from statistics import median


RESULTS = Path(__file__).resolve().parent / "results"
GRAPHS = ("CollegeMsg", "Email-Eu", "MathOverflow")
WEIGHTS = ((4, 1), (1, 1), (1, 4))
BANDS = (("2-10", 10), ("11-30", 30), ("31-100", 100), (">100", math.inf))


def read(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def panel():
    full = {}
    for r in read("frontiers.csv"):
        if (r["direction"], r["score"], r["k1"], r["k2"], r["r1"], r["r2"]) != (
                "in", "log", "1", "2", "1", "1"):
            continue
        key = r["graph"], int(r["node"])
        assert key not in full and r["certified"] == "1"
        full[key] = r
    assert len(full) == 1198

    rows = []
    for r in read("weights.csv"):
        graph = r["graph"]
        ref = full.pop((graph, int(r["node"])))
        degree = max(int(ref["a"]), int(ref["b"]))
        assert graph in GRAPHS and 2 <= int(ref["c"]) <= degree
        band = next(label for label, high in BANDS if degree <= high)
        v1, v2, left, mid, right = values = tuple(
            F(r[k]) for k in ("V1", "V2", "J41", "J11", "J14"))
        gap = mid - v1 - v2
        assert min(values) >= 0 and gap == F(ref["exact_gap"])
        for name, value in zip(("first", "second", "sep", "joint", "gap"),
                               (v1, v2, v1 + v2, mid, gap)):
            assert math.isclose(float(value), float(ref[name]), rel_tol=1e-10, abs_tol=1e-10)
        for (a, b), j in zip(WEIGHTS, values[2:]):
            separate = a * v1 + b * v2
            assert j >= separate and (j > separate) == bool(int(ref["strict"]))
        assert left + right <= 5 * mid
        if left + right == 0:
            assert mid == 0
        rows.append((graph, band, values))
    assert not full
    return rows


def invert(s20, s80):
    """Solve 5 s20 = 4 V1 + V2 and 5 s80 = V1 + 4 V2."""
    return (4 * s20 - s80) / 3, (4 * s80 - s20) / 3


def demand(values):
    n = len(values)
    v1, v2, *joint = [sum(column) / n for column in zip(*values)]
    settings = []
    for (a, b), objective in zip(WEIGHTS, joint):
        separate = (a * v1 + b * v2) / (a + b)
        shared = objective / (a + b)
        gap = shared - separate
        settings.append(dict(weights=[a, b], length_two_share=F(b, a+b),
                             separate=separate, joint=shared, gap=gap,
                             excess_pct=100 * gap / separate))
    recovered = invert(settings[0]["separate"], settings[2]["separate"])
    assert recovered == (v1, v2) and sum(recovered) == 2 * settings[1]["separate"]
    steps = []
    for low, high in zip(settings, settings[1:]):
        steps.append(dict(gap_increment=high["gap"] - low["gap"],
                          gap_growth_pct=100 * (high["gap"] / low["gap"] - 1),
                          excess_increment_pp=high["excess_pct"] - low["excess_pct"],
                          excess_factor=high["excess_pct"] / low["excess_pct"]))
    return dict(n=n, strict=sum(m > x + y for x, y, _, m, _ in values),
                V1=v1, V2=v2, ratio_V1_V2=v1/v2, inverted_means=recovered,
                settings=settings, consecutive_changes=steps,
                gap_factor_80_over_20=settings[2]["gap"] / settings[0]["gap"],
                excess_factor_80_over_20=settings[2]["excess_pct"] / settings[0]["excess_pct"])


def single_plan(values):
    # Two equally likely workloads, each with total weight five. A single
    # equal-weight optimum costs 5*J11/10 per request, retuning costs
    # (J41+J14)/10. The pooled ratio uses the sum of retuned costs.
    n = len(values)
    tuned = [left + right for _, _, left, _, right in values]
    shared = [5 * mid for _, _, _, mid, _ in values]
    positive = [100 * (s - t) / t for s, t in zip(shared, tuned) if s > t]
    difference = sum(shared) - sum(tuned)
    return dict(n=n, strict=len(positive), strict_pct=F(100 * len(positive), n),
                equality=n-len(positive), zero_tuned_cost=tuned.count(0),
                tuned=sum(tuned) / (10 * n), single=sum(shared) / (10 * n),
                gap=difference / (10 * n), penalty_pct=100 * difference / sum(tuned),
                median_vertex_penalty_pct_given_strict=median(positive) if positive else None)


def main():
    rows = panel()
    all_values = [v for _, _, v in rows]
    networks = {g: [v for graph, _, v in rows if graph == g] for g in GRAPHS}
    pooled = demand(all_values)
    by_graph = {g: demand(v) for g, v in networks.items()}
    order = [sorted(GRAPHS, key=lambda g: by_graph[g]["settings"][i]["excess_pct"],
                    reverse=True) for i in range(len(WEIGHTS))]
    assert order == [["MathOverflow", "CollegeMsg", "Email-Eu"]] * 3
    assert pooled["strict"] == 1053
    printed = [(f'{float(r["separate"]):.5f}', f'{float(r["joint"]):.5f}',
                f'{float(r["gap"]):.5f}', f'{float(r["excess_pct"]):.3f}')
               for r in pooled["settings"]]
    assert printed == [("0.83395", "0.84086", "0.00691", "0.828"),
                       ("0.62222", "0.63942", "0.01720", "2.764"),
                       ("0.41048", "0.43540", "0.02492", "6.070")]
    rounded = invert(F(printed[0][0]), F(printed[2][0]))
    inversion_errors = [abs(x-y) for x, y in zip(rounded, pooled["inverted_means"])]

    total = single_plan(all_values)
    assert (total["strict"], total["equality"]) == (522, 676)
    strata = {}
    for label, _ in BANDS:
        group = [(g, v) for g, band, v in rows if label == band]
        summary = single_plan([v for _, v in group])
        summary["by_network"] = {}
        for graph in GRAPHS:
            subset = [v for g, v in group if g == graph]
            if subset:
                summary["by_network"][graph] = single_plan(subset)
        strata[label] = summary
    assert sum(s["strict"] for s in strata.values()) == total["strict"]
    report = dict(
        demand=dict(pooled=pooled, by_network=by_graph, descending_excess_order=order,
                    inversion_of_rounded_separate=rounded,
                    absolute_errors_from_rounding=inversion_errors),
        single_plan=dict(pooled=total, by_network={g: single_plan(v) for g, v in networks.items()},
                         by_larger_degree=strata))
    (RESULTS / "demand.json").write_text(
        json.dumps(report, indent=2, default=float, allow_nan=False) + "\n", encoding="utf-8")
    print(f'Checked {len(rows)} vertices, {total["strict"]} strict single-plan penalties.')
    print("Wrote results/demand.json")


if __name__ == "__main__":
    main()
