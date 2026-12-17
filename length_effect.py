"""Separate length and replay comparisons on the incoming log-score panel.

Run from study with python -B length_effect.py [--data inputs].
The table entries are ratios/differences of two equally weighted vertex means.
"""
import argparse
import csv
import json
import math
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from joint import dist, program, snapshots
from validate import read_rows, sorted_endpoint


def singleton(A, B, f, floor, mu):
    """Exact minimum at an absolute replay floor, certified after a numerical LP.

    In addition to unrestricted score pairs, reserve mass on parallel diagonal
    arcs for equal IDs. A common ID can take at most 1/max(a,b). Any feasible
    coupling can mark exactly 'floor' of its replay mass. Conversely, split
    each marked arc across the common IDs of that score and allocate the
    remaining flows among IDs according to their residual marginal masses.
    These unmarked flows can produce extra replay, as allowed by a lower bound.
    """
    left, right, shared = [Counter(f[v] for v in ids) for ids in (A, B, A & B)]
    a, b = len(A), len(B)
    scale = math.lcm(a, b, floor.denominator)
    x, y = sorted(left), sorted(right)
    rhs = ([left[s] * (scale // a) for s in x] + [right[t] * (scale // b) for t in y]
           + [int(scale * floor)])
    # Each arc stores row indices, squared cost and optional upper capacity.
    arcs = [((i, len(x) + j), (s-t)**2, None)
            for i, s in enumerate(x) for j, t in enumerate(y)]
    for s in sorted(shared):
        rows = (x.index(s), len(x) + y.index(s), len(x) + len(y))
        arcs.append((rows, 0, shared[s] * (scale // max(a, b))))
    matrix = np.zeros((len(rhs), len(arcs)))
    for j, (rows, _, _) in enumerate(arcs):
        matrix[list(rows), j] = 1
    fit = linprog([cost for _, cost, _ in arcs], A_eq=matrix, b_eq=rhs,
                  bounds=[(0, cap) for _, _, cap in arcs], method="highs-ds")
    if not fit.success:
        raise ArithmeticError(fit.message)
    # Only accept reconstructed rational flows/potentials after checking
    # feasibility and equality of primal cost and dual lower bound exactly.
    dual = [Q(float(v)).limit_denominator(1000) for v in fit.eqlin.marginals]
    lower = sum(p*q for p, q in zip(dual, rhs))
    used, primal = [Q(0)] * len(rhs), Q(0)
    for raw, (rows, cost, cap) in zip(fit.x, arcs):
        flow = Q(float(raw)).limit_denominator(1000)
        assert flow >= 0 and (cap is None or flow <= cap)
        for i in rows:
            used[i] += flow
        primal += cost * flow
        reduced = cost - sum(dual[i] for i in rows)
        if cap is None:
            assert reduced >= 0
        else:
            lower += cap * min(0, reduced)
    assert used == rhs and primal == lower
    return primal / scale - mu**2


def table(path, columns):
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as src:
        for row in csv.DictReader(src):
            key = row["graph"], int(row["node"])
            assert key not in rows
            rows[key] = tuple(Q(row[col]) for col in columns)
    return rows


def reference_pairs(A, B, f):
    """Independent marginal variances and the fixed injection covariance."""
    S, L = sorted((A, B), key=len)
    m, n = len(S), len(L)
    avg = Q(sum(f[v] for v in S), m)
    weights = sorted([f[v]-avg for v in S-L] + [Q(0)]*(n-m))
    dot = sum((f[v]-avg)*f[v] for v in S & L)
    dot += sum(w*t for w, t in zip(weights, sorted(f[v] for v in L-S)))
    def s2(X):
        return (sum(f[v]**2 for v in X) - Q(sum(f[v] for v in X)**2, len(X))) / (len(X)-1)
    u, v = s2(S), s2(L)
    correction = u/m + v/n
    independent = tuple((u+v)/k - correction for k in (1, 2))
    injection = tuple(independent[k-1] - 2*Q(m, n)*(Q(1, k)-Q(1, m))*dot/(m-1)
                      for k in (1, 2))
    return independent, injection, correction


def pair_summary(pair):
    x, y = pair
    return dict(mean1=float(x), mean2=float(y), difference=float(x-y), ratio=float(x/y))


def main(data, out):
    fronts = read_rows(out/"frontiers.csv")
    endpoint = table(out/"weights.csv", ["V1", "V2"])
    controls = table(out/"controls.csv", ["ind1", "ind2"])
    projection = table(out/"projection.csv", ["exact"])
    assert fronts.keys() == endpoint.keys() == controls.keys() == projection.keys()
    vertices, err = [], 0.
    for graph, old, new in snapshots(data, True):
        for node in sorted(old.keys() & new.keys()):
            A, B = old[node], new[node]
            C = A & B
            if A == B or len(C) < 2:
                continue
            key = graph, node
            panel = fronts.pop(key)
            a, b, c = len(A), len(B), len(C)
            n = max(a, b)
            p1, p2 = Q(c, n), Q(c*(c-1), n*(n-1))
            f = {i: (len(old.get(i, ()))+1).bit_length()-1 for i in A | B}
            mu = Q(sum(f[v] for v in B), b) - Q(sum(f[v] for v in A), a)
            ind, inj, correction = reference_pairs(A, B, f)
            zero, own = [tuple(sorted_endpoint(A, B, f, k, ceiling) for k in (1, 2))
                         for ceiling in (False, True)]
            assert ind == controls[key] and (sum(inj),) == projection[key]
            assert own == endpoint[key]
            for flag, pair in enumerate((zero, own)):
                row = panel[flag, flag]
                assert tuple(int(row[s]) for s in "abc") == (a, b, c)
                assert tuple(map(float, pair)) == (float(row["first"]), float(row["second"]))
            matched = singleton(A, B, f, p2, mu)
            assert 0 <= zero[0] <= matched <= own[0] <= inj[0]
            assert 0 <= zero[1] <= own[1] <= inj[1] and 0 < p2 < p1
            # Independent implementation via marked trajectories, using a
            # relative floor because program scales by the singleton ceiling.
            left, right = [dist(X, C, f, [1]) for X in (A, B)]
            check = program(left, right, [1], mu, [float(p2/p1)])[0]
            err = max(err, abs(float(matched) - check))
            assert err <= 1e-8
            vertices.append(dict(graph=graph, node=node, p1=p1, p2=p2,
                                 correction=correction, independent=ind, fixed_injection=inj,
                                 zero=zero, common_p2=(matched, own[1]), own=own))
    assert not fronts and len(vertices) == 1198
    N = len(vertices)
    scalar = lambda field: sum(row[field] for row in vertices) / N
    means = {name: tuple(sum(r[name][i] for r in vertices)/N for i in (0, 1))
             for name in ("independent", "fixed_injection", "zero", "common_p2", "own")}
    # Independent sampling with replacement keeps the same singleton variance.
    base = means["independent"][0]
    means["independent_with_replacement"] = (base, base/2)
    assert base/2 - means["independent"][1] == scalar("correction")/2
    path = ("independent_with_replacement", "independent", "zero", "common_p2", "own")
    transitions = {}
    for start, end in zip(path, path[1:]):
        a, b = means[start]
        x, y = means[end]
        transitions[start + "_to_" + end] = dict(
            delta_mean1=float(x-a), delta_mean2=float(y-b),
            delta_difference=float((x-y)-(a-b)), delta_ratio=float(x/y-a/b),
            ratio_multiplier=float((x/y)/(a/b)))
    summary = dict(n=N, graph_counts=Counter(r["graph"] for r in vertices),
                   mean_p1=float(scalar("p1")), mean_p2=float(scalar("p2")),
                   mean_s2_A_over_a_plus_s2_B_over_b=float(scalar("correction")),
                   pairs={k: pair_summary(v) for k, v in means.items()},
                   changes_along_specified_path=transitions,
                   vertices_strict_common_to_own=sum(r["common_p2"][0] < r["own"][0] for r in vertices),
                   certified_common_singletons=N, max_abs_marked_lp_error=err)
    report = dict(summary=summary, vertices=vertices)
    (out/"length_effect.json").write_text(json.dumps(report, default=str, indent=2)+"\n",
                                          encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("inputs"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    main(args.data, args.out)
