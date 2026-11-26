"""Exact fixed-fanout coupling frontiers on consecutive temporal graph snapshots.

Example: python frontier.py --data CollegeMsg.txt.gz email-Eu-core-temporal.txt.gz
  sx-mathoverflow-a2q.txt.gz --out frontier_rows.csv
"""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix


def support(neighbors, k, feature):
    batches = list(itertools.combinations(sorted(neighbors), k))
    values = np.array([math.fsum(feature[v] for v in batch) / k for batch in batches])
    return batches, values


def quantile_solution(x, y, a, b, common_i, common_j, delta):
    """Optimal centered second moment and maximum identity on its optimal face.

    Residual marginals a,b may sum to less than one. Their common score groups
    have one equal-score transport block each, of flow given by quantile overlap.
    Any identity flow chosen inside these blocks can be extended by routing the
    residual mass within each score group according to the block transport.
    """
    ux, ix = np.unique(x, return_inverse=True)
    uy, iy = np.unique(y, return_inverse=True)
    pa = np.bincount(ix, weights=a, minlength=len(ux))
    pb = np.bincount(iy, weights=b, minlength=len(uy))
    caps = Counter()
    for i, j in zip(common_i, common_j):
        assert x[i] == y[j]
        caps[x[i]] += min(a[i], b[j])
    i = j = 0
    cost = identity = 0.0
    while i < len(ux) and j < len(uy):
        mass = min(pa[i], pb[j])
        cost += mass * (uy[j] - ux[i] - delta) ** 2
        if ux[i] == uy[j]:
            identity += min(mass, caps[ux[i]])
        pa[i] -= mass
        pb[j] -= mass
        if pa[i] <= 1e-15:
            i += 1
        if pb[j] <= 1e-15:
            j += 1
    return float(cost), float(identity)


def linear_problem(x, y, common_i, common_j, delta):
    m, n = len(x), len(y)
    offsets = np.arange(m * n)
    rows = np.concatenate([offsets // n, m + offsets % n])
    columns = np.tile(offsets, 2)
    marginals = coo_matrix((np.ones(2 * m * n), (rows, columns)),
                           shape=(m + n, m * n)).tocsr()
    targets = np.r_[np.full(m, 1 / m), np.full(n, 1 / n)]
    mask = np.zeros(m * n)
    mask[common_i * n + common_j] = 1
    costs = ((y[None, :] - x[:, None] - delta) ** 2).ravel()
    return marginals[:-1], targets[:-1], mask, costs


def solve_lp(problem, minimum_copy=0.0, max_cost=None):
    eq, targets, copy, costs = problem
    if max_cost is None:
        objective, row, rhs = costs, -copy, -minimum_copy
    else:
        objective, row, rhs = -copy, costs, max_cost
    result = linprog(objective, A_ub=csr_matrix(row[None, :]), b_ub=[rhs],
                     A_eq=eq, b_eq=targets, bounds=(0, None), method='highs',
                     options={'primal_feasibility_tolerance': 1e-9,
                              'dual_feasibility_tolerance': 1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    if np.max(np.abs(eq @ result.x - targets)) > 2e-8:
        raise ArithmeticError('LP marginal residual')
    return float(costs @ result.x), float(copy @ result.x)


def frontier(old, new, k, feature, rhos, check_free=False):
    left, x = support(old, k, feature)
    right, y = support(new, k, feature)
    index = {batch: j for j, batch in enumerate(right)}
    common_i = np.array([i for i, batch in enumerate(left) if batch in index], dtype=int)
    common_j = np.array([index[left[i]] for i in common_i], dtype=int)
    a, b = np.full(len(x), 1 / len(x)), np.full(len(y), 1 / len(y))
    cap = min(a[0], b[0])
    pmax = float(len(common_i) * cap)
    delta = float(y.mean() - x.mean())
    vmin, free = quantile_solution(x, y, a, b, common_i, common_j, delta)
    problem = linear_problem(x, y, common_i, common_j, delta)
    scale = max(1.0, max(problem[-1]))
    if check_free:
        _, free_lp = solve_lp(problem, max_cost=vmin)
        if abs(free - free_lp) > 2e-6:
            raise ArithmeticError(f'Free-threshold LP mismatch: {free}, {free_lp}')
    rows = []
    last = vmin
    for rho in rhos:
        reserve = rho * cap
        ar, br = a.copy(), b.copy()
        ar[common_i] -= reserve
        br[common_j] -= reserve
        residual, extra = quantile_solution(x, y, ar, br, common_i, common_j, delta)
        copied = pmax * rho
        uniform_var = copied * delta ** 2 + residual
        lp_var, lp_identity = solve_lp(problem, minimum_copy=copied)
        tol = 2e-8 * scale
        if (lp_var + tol < last or lp_var > uniform_var + tol or
                lp_identity < copied - 2e-8 or lp_identity > pmax + 2e-8 or
                (rho in (0.0, 1.0) and abs(lp_var - uniform_var) > tol) or
                (copied <= free + 1e-12 and abs(vmin - lp_var) > tol)):
            raise ArithmeticError('Inconsistent feasible costs, endpoint or copy probability')
        last = lp_var
        rows.append(dict(k=k, n_old=len(old), n_new=len(new), n_shared=len(old & new),
                         support_old=len(x), support_new=len(y), delta=delta,
                         independent_var=float(x.var() + y.var()),
                         independent_copy=float(len(common_i) / (len(x) * len(y))),
                         max_copy=pmax, free_copy=free, scalar_var=vmin, rho=rho,
                         required_copy=copied, uniform_var=float(uniform_var),
                         uniform_copy=float(copied + extra), lp_var=lp_var,
                         lp_copy=lp_identity))
    return rows


def self_test():
    # All four shared features need not be treated alike: unequal score gaps
    # make the optimal placement of a limited amount of identity probability matter.
    old = {0, 1, 2, 3, 4}
    new = {1, 2, 3, 4, 5}
    examples = [
        (old, new, 2, [0, 1, 2, 4, 5, 10]),
        (old, new, 2, [0, 1, 1, 3, 3, 5]),
        (old, new, 2, [2] * 6),
        (old, old, 2, [0, 1, 1, 3, 3, 5]),
        ({0, 1, 2}, {3, 4, 5}, 2, [0, 1, 1, 3, 3, 5]),
        (old, {1, 2, 3}, 2, [0, 1, 2, 3, 4]),
    ]
    reports = []
    for a, b, k, v in examples:
        rows = frontier(a, b, k, v, [0, .25, .5, .75, 1], check_free=True)
        reports.append(rows)
    assert max(r['uniform_var'] - r['lp_var'] for r in reports[0]) > 1e-3
    assert reports[0][-1]['lp_var'] > reports[0][0]['lp_var'] + 1e-3
    assert abs(reports[2][0]['free_copy'] - reports[2][0]['max_copy']) < 1e-9
    return {'examples': len(examples), 'rho_grid': [0, .25, .5, .75, 1],
            'asymmetric_example': reports[0], 'tie_example': reports[1]}


def dataset_rows(path, args):
    from experiment import load_snapshots
    snapshots, metadata = load_snapshots(path, args.seed)
    variant, old, new = next(s for s in snapshots if s[0] == 'temporal_halves')
    feature = {v: math.log1p(len(old.get(v, ()))) for targets in (old, new)
               for nbrs in targets.values() for v in nbrs}
    eligible = []
    groups = Counter()
    for node in sorted(old.keys() & new.keys()):
        a, b = old[node], new[node]
        if min(len(a), len(b)) < args.k:
            groups['low_degree'] += 1
        elif max(math.comb(len(a), args.k), math.comb(len(b), args.k)) > args.max_support:
            groups['large_support'] += 1
        elif a == b:
            groups['identical_neighborhood'] += 1
        elif len(a & b) < args.k:
            groups['no_common_batch'] += 1
        else:
            eligible.append(node)
    # Hash-based uniform ranking, independent of labels, feature values and outcomes.
    def rank(node):
        return hashlib.sha256(f'{args.seed}|{path.name}|{node}'.encode()).digest()
    selected = sorted(eligible, key=rank)[:args.max_nodes]
    results = []
    for i, node in enumerate(selected):
        a, b = old[node], new[node]
        values = frontier(a, b, args.k, feature, args.rho, check_free=False)
        for result in values:
            results.append(dict(dataset=path.name, variant=variant, node=int(node),
                                nested=int(a <= b or b <= a), **result))
    counts = dict(eligible=len(eligible), sampled=len(selected), **groups)
    return results, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, nargs='+')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--seed', type=int, default=1729)
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--max-support', type=int, default=36)
    parser.add_argument('--max-nodes', type=int, default=35, help='Per dataset')
    parser.add_argument('--rho', type=float, nargs='+', default=[0, .25, .5, .75, 1])
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        if not args.data:
            return
    if not args.data or not args.out:
        parser.error('Supply --data and --out for dataset evaluation.')
    if any(r < 0 or r > 1 for r in args.rho) or min(args.k, args.max_nodes, args.max_support) < 1:
        parser.error('Invalid size or probability.')
    args.rho = sorted(set([0.0, 1.0, *args.rho]))
    all_rows = []
    counts = {}
    for path in args.data:
        rows, counts[path.name] = dataset_rows(path, args)
        all_rows.extend(rows)
    if not all_rows:
        raise RuntimeError('No eligible nodes.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(dict(seed=args.seed, k=args.k, max_support=args.max_support,
                          max_nodes=args.max_nodes, rho=args.rho, selection=counts,
                          output_rows=len(all_rows)), indent=2))


if __name__ == '__main__':
    main()
