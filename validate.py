"""Audit the incoming log-score (1,2) frontiers using two independent oracles.

The only routine reused from joint.py is the hashed input / snapshot reader.
Run python validate.py from the study directory.
"""

import csv
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from joint import snapshots


FLOORS = ((0, 0), (0, 1), (1, 0), (1, 1), (0.5, 0.5))
NAMES = ("first", "second", "joint")
TOL = 1e-8


def read_rows(path):
    rows = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            if (row["direction"], row["score"], row["k1"], row["k2"]) != (
                "in", "log", "1", "2"
            ):
                continue
            key = row["graph"], int(row["node"])
            floor = float(row["r1"]), float(row["r2"])
            if floor not in FLOORS or floor in rows[key]:
                raise ValueError(("unexpected or duplicate floor", key, floor))
            rows[key][floor] = row
    if len(rows) != 1198 or any(set(r) != set(FLOORS) for r in rows.values()):
        raise ValueError("Expected 1,198 incoming neighborhoods with five floors each")
    return dict(rows)


def sum_histogram(ids, scores, k):
    counts = Counter(scores[i] for i in ids)
    if k == 1:
        return counts
    hist = Counter()
    for s, n in counts.items():
        if n >= 2:
            hist[2 * s] += math.comb(n, 2)
    for (s, m), (t, n) in combinations(counts.items(), 2):
        hist[s + t] += m * n
    return hist


def sorted_endpoint(A, B, scores, k, at_ceiling):
    """Reserve shared labeled subsets at the ceiling, then match residual quantiles."""
    a, b = math.comb(len(A), k), math.comb(len(B), k)
    den = math.lcm(a, b)
    common = sum_histogram(A & B, scores, k) if at_ceiling else Counter()
    unit = den // max(a, b)

    def residual(ids, size):
        hist = sum_histogram(ids, scores, k)
        if sum(hist.values()) != size:
            raise ArithmeticError("Subset count mismatch")
        return [[s, hist[s] * (den // size) - common[s] * unit] for s in sorted(hist)]

    left, right = residual(A, a), residual(B, b)
    i = j = transported = first = second = 0
    while i < len(left) and j < len(right):
        mass = min(left[i][1], right[j][1])
        if mass < 0:
            raise ArithmeticError("Negative residual mass")
        diff = right[j][0] - left[i][0]
        transported += mass
        first += mass * diff
        second += mass * diff**2
        left[i][1] -= mass
        right[j][1] -= mass
        i += left[i][1] == 0
        j += right[j][1] == 0
    reserved = math.comb(len(A & B), k) * unit if at_ceiling else 0
    if transported + reserved != den:
        raise ArithmeticError("Residual mass mismatch")
    # The reserved diagonal has zero displacement. Both moments use total mass.
    return Fraction(second, den * k**2) - Fraction(first, den * k)**2


def raw_problem(A, B, scores, fanouts, weights=None):
    """Enumerate actual ID subsets for one fanout, ordered ID pairs for two."""
    enumerate_support = permutations if len(fanouts) == 2 else combinations
    x = list(enumerate_support(sorted(A), max(fanouts)))
    y = list(enumerate_support(sorted(B), max(fanouts)))
    m, n = len(x), len(y)
    ids = np.arange(m * n)
    constraints = coo_matrix(
        (np.ones(2 * m * n), (np.r_[ids // n, m + ids % n], np.tile(ids, 2))),
        shape=(m + n, m * n),
    ).tocsr()
    rhs = np.r_[np.full(m, 1 / m), np.full(n, 1 / n)]
    mean = sum(scores[i] for i in B) / len(B) - sum(scores[i] for i in A) / len(A)
    cost = np.zeros((m, n))
    replay, ceilings = [], []
    for j,k in enumerate(fanouts):
        lx = [frozenset(p[:k]) for p in x]
        ly = [frozenset(p[:k]) for p in y]
        sx = np.array([sum(scores[i] for i in s) / k for s in lx])
        sy = np.array([sum(scores[i] for i in s) / k for s in ly])
        cost += (1 if weights is None else weights[j]) * (sy[None, :] - sx[:, None] - mean) ** 2
        replay.append([float(s == t) for s in lx for t in ly])
        ceilings.append(math.comb(len(A & B), k) / math.comb(max(len(A), len(B)), k))
    upper = -np.array(replay)

    def solve(ratios):
        bounds = -np.array([ratios[k - 1] for k in fanouts]) * ceilings
        fit = linprog(
            cost.ravel(), A_eq=constraints, b_eq=rhs, A_ub=upper, b_ub=bounds,
            bounds=(0, None), method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not fit.success:
            raise RuntimeError(fit.message)
        residual = max(
            float(np.max(np.abs(constraints @ fit.x - rhs))),
            float(np.max(upper @ fit.x - bounds)), float(-np.min(fit.x)),
        )
        return float(fit.fun), residual

    return solve


def compare(maxima, row, expected):
    for name, value in expected.items():
        error = abs(float(row[name]) - float(value))
        if not math.isfinite(error):
            raise ArithmeticError(("Nonfinite comparison", name, row))
        maxima[name] = max(maxima[name], error)


def validate(data, csv_path):
    rows = read_rows(csv_path)
    nodes, small = Counter(), Counter()
    errors = {r: dict.fromkeys(NAMES, 0.0) for r in FLOORS}
    endpoints = dict.fromkeys(NAMES[:2], 0.0)
    max_residual = 0.0
    for graph, old, new in snapshots(data, True):
        for u in sorted(old.keys() & new.keys()):
            A, B = old[u], new[u]
            if A == B or len(A & B) < 2:
                continue
            key = graph, u
            panel = rows.pop(key)
            nodes[graph] += 1
            scores = {i: math.floor(math.log2(1 + len(old.get(i, ())))) for i in A | B}
            exact = {
                (k, r): sorted_endpoint(A, B, scores, k, r)
                for k in (1, 2) for r in (0, 1)
            }
            for ratios, row in panel.items():
                if tuple(int(row[s]) for s in "abc") != (len(A), len(B), len(A & B)):
                    raise ValueError(("Neighborhood sizes differ", key))
                if ratios != (0.5, 0.5):
                    compare(endpoints, row, dict(first=exact[1, ratios[0]], second=exact[2, ratios[1]]))
            if max(len(A), len(B)) > 7:
                continue
            small[graph] += 1
            solvers = [raw_problem(A, B, scores, K) for K in ((1,), (2,), (1, 2))]
            for ratios, row in panel.items():
                expected = {}
                for name, solve in zip(NAMES, solvers):
                    expected[name], residual = solve(ratios)
                    max_residual = max(max_residual, residual)
                compare(errors[ratios], row, expected)
    if rows or not small:
        raise ValueError(("Panel coverage mismatch", len(rows), sum(small.values())))
    n, m = sum(nodes.values()), sum(small.values())
    raw_max = {s: max(v[s] for v in errors.values()) for s in NAMES}
    worst = max(max_residual, *raw_max.values(), *endpoints.values())
    return {
        "panel": "incoming log score, fanouts 1 and 2",
        "absolute_tolerance": TOL,
        "passed": worst <= TOL,
        "raw_labeled_lp": {
            "maximum_degree": 7, "neighborhoods": m, "by_graph": dict(small),
            "floor_rows": m * len(FLOORS), "lp_solves": 3 * m * len(FLOORS),
            "comparisons_per_objective": m * len(FLOORS),
            "max_abs_error": raw_max, "max_constraint_violation": max_residual,
            "by_floor": [
                {"ratios": r, "neighborhoods": m, "max_abs_error": errors[r]}
                for r in FLOORS
            ],
        },
        "sorted_single_endpoints": {
            "neighborhoods": n, "by_graph": dict(nodes), "floor_rows": 4 * n,
            "distinct_values": 4 * n, "csv_comparisons": 8 * n,
            "max_abs_error": endpoints,
        },
    }


if __name__ == "__main__":
    results = Path("results")
    report = validate(Path("inputs"), results / "frontiers.csv")
    text = json.dumps(report, indent=2, allow_nan=False)
    (results / "validation.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    if not report["passed"]:
        raise SystemExit("Validation exceeded the absolute tolerance")
