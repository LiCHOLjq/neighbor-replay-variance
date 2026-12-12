"""Compile exact batch reuse and variance frontiers from finite integer feature histograms."""

import argparse
import csv
import functools
import hashlib
import itertools
import json
import math
import operator
import platform
import sys
from collections import Counter
from fractions import Fraction
from numbers import Rational
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

from experiment import load_snapshots, stratum
from frontier import frontier

GRID = [0, .25, .5, .75, 1]
ENCODINGS = ('log2_floor', 'cap31')
SOLVER_BRANCHES = ('free', 'ceiling', 'single', 'lp')


def _integer(value, name):
    """Convert integer scalars before any arithmetic, without truncating floats."""
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f'{name} must be an integer, got {type(value).__name__}') from None


def _integer_histogram(hist):
    counts = {}
    for score, count in hist.items():
        score = _integer(score, 'Histogram score')
        count = _integer(count, 'Histogram count')
        if count < 0:
            raise ValueError('Histogram counts must be nonnegative')
        if count:
            counts[score] = count
    return counts


def _integer_inputs(ha, hb, hc, k):
    k = _integer(k, 'Fanout')
    ha, hb, hc = map(_integer_histogram, (ha, hb, hc))
    if k <= 0 or not ha or not hb:
        raise ValueError('Positive fanout and two nonempty marginal histograms required')
    if any(count > min(ha.get(x, 0), hb.get(x, 0)) for x, count in hc.items()):
        raise ValueError('Common batch count exceeds a marginal count')
    return ha, hb, hc, k


def all_histograms(neighbors, feature, sizes):
    """Coefficient of t^k z^s in product_v (1 + t*z^f(v)); Python integers."""
    sizes = tuple(_integer(k, 'Fanout') for k in sizes)
    if any(k < 0 for k in sizes):
        raise ValueError('Histogram degrees must be nonnegative')
    max_k = min(max(sizes), len(neighbors))
    levels = [Counter() for _ in range(max_k + 1)]
    levels[0][0] = 1
    used = 0
    values = Counter(_integer(feature[v], 'Feature value') for v in neighbors)
    for value, multiplicity in sorted(values.items()):
        choices = [math.comb(multiplicity, m) for m in range(min(max_k, multiplicity) + 1)]
        for degree in range(min(max_k, used + multiplicity), 0, -1):
            current = levels[degree]
            for copies in range(max(1, degree - used), min(degree, multiplicity) + 1):
                shift = copies * value
                factor = choices[copies]
                for prev, count in levels[degree - copies].items():
                    current[prev + shift] += factor * count
        used += multiplicity
    return {k: dict(sorted(levels[k].items())) if k <= max_k else {} for k in sizes}


def integer_transport(left, right, caps):
    """Squared displacement and permissible identical flow, both in integer mass units."""
    left, right, caps = map(_integer_histogram, (left, right, caps))
    return _ordered_transport(dict(sorted(left.items())), dict(sorted(right.items())), caps)


def _ordered_transport(left, right, caps):
    """Internal sweep on ascending Python-integer score bins."""
    a = iter((v, p) for v, p in left.items() if p > 0)
    b = iter((v, p) for v, p in right.items() if p > 0)
    x, m = next(a, (0, 0))
    y, n = next(b, (0, 0))
    cost = free = 0
    while m and n:
        step = min(m, n)
        cost += step * (x - y) ** 2
        if x == y:
            free += min(step, caps.get(x, 0))
        m -= step
        n -= step
        if not m:
            x, m = next(a, (0, 0))
        if not n:
            y, n = next(b, (0, 0))
    if m or n:
        raise ArithmeticError('Unbalanced residual measures')
    return cost, free


def endpoints(ha, hb, hc, k):
    record, _ = _endpoint_data(*_integer_inputs(ha, hb, hc, k))
    return record


def _endpoint_data(ha, hb, hc, k):
    """Return the public record and the exact mean-shift numerator for the LP."""
    na, nb = sum(ha.values()), sum(hb.values())
    den = na * nb
    a = {x: ha[x] * nb for x in sorted(ha)}
    b = {x: hb[x] * na for x in sorted(hb)}
    caps = {x: n * min(na, nb) for x, n in hc.items()}
    delta = sum(x * n for x, n in b.items()) - sum(x * n for x, n in a.items())
    low_cost, free = _ordered_transport(a, b, caps)
    # All diagonal flow is fixed at maximum reuse; it has zero uncentered cost.
    hi_cost, _ = _ordered_transport({x: n - caps.get(x, 0) for x, n in a.items()},
                                    {x: n - caps.get(x, 0) for x, n in b.items()}, {})
    low_var_num = low_cost * den - delta**2
    hi_var_num = hi_cost * den - delta**2
    vmax = sum(caps.values())
    if not (0 <= low_var_num <= hi_var_num and 0 <= free <= vmax <= den):
        raise ArithmeticError('Invalid exact frontier bounds')
    if (free == vmax) != (low_var_num == hi_var_num):
        raise ArithmeticError('Free reuse and variance equality disagree')
    return dict(support_old=na, support_new=nb, common_batches=sum(hc.values()),
                old_scores=len(ha), new_scores=len(hb), common_id_scores=len(hc),
                mass_den=den, max_copy_num=vmax, free_copy_num=free,
                min_var_num=low_var_num, endpoint_var_num=hi_var_num, var_den=den**2 * k**2,
                delta=delta / (den * k), max_copy=vmax / den, free_copy=free / den,
                min_var=low_var_num / (den**2 * k**2),
                endpoint_var=hi_var_num / (den**2 * k**2)), delta


class _GroupedProblem(tuple):
    """Keep the seven LP fields indexable and retain the exact input histograms."""

    def __new__(cls, fields, histograms, full_eq, marginals, record):
        obj = super().__new__(cls, fields)
        obj.histograms = histograms
        obj.full_eq = full_eq
        obj.marginals = marginals
        obj.endpoints = record
        return obj


def grouped_problem(ha, hb, hc, k):
    """Separate ID-carrying parallel arcs on diagonal score pairs, with exact capacities."""
    ha, hb, hc, k = _integer_inputs(ha, hb, hc, k)
    record, delta_num = _endpoint_data(ha, hb, hc, k)
    xs, ys = sorted(ha), sorted(hb)
    ix = {v: i for i, v in enumerate(xs)}
    iy = {v: i for i, v in enumerate(ys)}
    scores = sorted(hc)
    m, n = len(xs), len(ys)
    na, nb = record['support_old'], record['support_new']
    old_mass = np.array([ha[x] / na for x in xs])
    new_mass = np.array([hb[y] / nb for y in ys])
    i = np.r_[np.repeat(np.arange(m), n), np.array([ix[z] for z in scores], dtype=int)]
    j = np.r_[np.tile(np.arange(n), m), np.array([iy[z] for z in scores], dtype=int)]
    ids = np.arange(len(i))
    full_eq = coo_matrix((np.ones(len(ids)*2), (np.r_[i, m+j], np.tile(ids, 2))),
                         shape=(m+n, len(ids))).tocsr()
    marginals = np.r_[old_mass, new_mass]
    # Recovering a tiny omitted bin by subtracting from one loses relative accuracy.
    keep = np.arange(m+n) != m + new_mass.argmax()
    # Cancel a common shift and center each displacement in Python integers.
    # Only the resulting ratio is rounded, even for scores outside int64.
    den = record['mass_den']
    scale = den * k
    centered = np.fromiter((((y - x) * den - delta_num) / scale for x in xs for y in ys),
                           dtype=float, count=m*n)
    cost = np.square(np.r_[centered, np.full(len(scores), -delta_num / scale)])
    if not np.isfinite(cost).all():
        raise OverflowError('Centered score costs exceed floating-point range')
    cap = np.array([hc[z] / max(na, nb) for z in scores])
    limits = np.column_stack([np.zeros(len(i)), np.r_[np.full(m*n, np.inf), cap]])
    identity = np.r_[np.zeros(m*n), np.ones(len(scores))]
    diagonal_offsets = np.array([ix[z]*n+iy[z] for z in scores], dtype=int)
    fields = (cost, full_eq[keep], marginals[keep], csr_matrix(-identity[None, :]),
              limits, cap, diagonal_offsets)
    return _GroupedProblem(fields, (ha, hb, hc, k), full_eq, marginals, record)


def _single_capacity_variance(problem, target):
    """Reserve the required mass in the only eligible bin, then optimally couple the residual."""
    ha, hb, hc, k = problem.histograms
    e = problem.endpoints
    s, = hc
    na, nb = e['support_old'], e['support_new']
    den = math.lcm(na, nb, target.denominator)
    left = {x: ha[x] * (den // na) for x in sorted(ha)}
    right = {x: hb[x] * (den // nb) for x in sorted(hb)}
    reserve = target.numerator * (den // target.denominator)
    left[s] -= reserve
    right[s] -= reserve
    remaining_cap = hc[s] * (den // max(na, nb)) - reserve
    raw_cost, extra = _ordered_transport(left, right, {s: remaining_cap})
    displacement = sum(x*n for x, n in right.items()) - sum(x*n for x, n in left.items())
    return ((raw_cost * den - displacement**2) / (den*k)**2, (reserve+extra)/den)


def solve_group(problem, target):
    """Return (minimum variance, attainable replay), or raise on unresolved LP feasibility."""
    return solve_group_with_branch(problem, target)[:2]


def solve_group_with_branch(problem, target):
    """Return variance, attainable replay, and the actual branch in dispatch order."""
    e = problem.endpoints
    # Fraction can retain NumPy integer components supplied by its caller.
    if isinstance(target, Rational):
        floor = Fraction(operator.index(target.numerator), operator.index(target.denominator))
    elif isinstance(target, np.floating):
        floor = Fraction(*target.as_integer_ratio())
    else:
        floor = Fraction(target)
    ceiling = Fraction(e['max_copy_num'], e['mass_den'])
    free = Fraction(e['free_copy_num'], e['mass_den'])
    # Treat the float representation of an exact endpoint as that endpoint.
    if isinstance(target, (float, np.floating)) and target == float(ceiling):
        floor = ceiling
    if not 0 <= floor <= ceiling:
        raise ValueError('Replay requirement lies outside the feasible interval')
    if floor <= free or (isinstance(target, (float, np.floating)) and target == float(free)):
        return e['min_var'], e['free_copy'], 'free'
    if floor == ceiling:
        return e['endpoint_var'], e['max_copy'], 'ceiling'
    if e['common_id_scores'] == 1:
        variance, actual = _single_capacity_variance(problem, floor)
        return variance, actual, 'single'

    cost, eq, rhs, copy, bounds, caps, positions = problem
    target = float(floor)
    smallest = min(target, min(problem.marginals), min(caps))
    # A power of two changes only the exponent of a binary floating-point mass.
    scale = 2.0 ** min(38, max(0, -math.frexp(smallest)[1] - 4))
    fit = linprog(cost, A_eq=eq, b_eq=rhs*scale, A_ub=copy, b_ub=[-target*scale], bounds=bounds*scale,
                  method='highs', options={'primal_feasibility_tolerance': 1e-9,
                                           'dual_feasibility_tolerance': 1e-9})
    if not fit.success:
        raise ArithmeticError(f'Numerical replay LP could not resolve the scaled masses: {fit.message}')
    flow = np.maximum(fit.x / scale, 0)
    tol = 1e-7
    if not np.allclose(problem.full_eq @ flow, problem.marginals, rtol=tol, atol=0):
        raise ArithmeticError('Numerical replay LP failed a relative row or column marginal check')
    tagged = flow[-len(caps):]
    if np.any(tagged > caps * (1 + tol)) or sum(tagged) < target * (1 - tol):
        raise ArithmeticError('Numerical replay LP failed a relative identity capacity or floor check')
    # Some untagged equal-score flow can also be assigned to identical batches.
    all_diag = flow[positions] + tagged
    actual = np.minimum(caps, all_diag).sum()
    variance = float(cost @ flow)
    if actual < target * (1 - tol):
        raise ArithmeticError('Numerical replay LP failed the achieved replay requirement')
    if variance < e['min_var'] * (1 - tol) or variance > e['endpoint_var'] * (1 + tol):
        raise ArithmeticError('Numerical replay LP objective is outside its exact endpoint bounds')
    return variance, float(actual), 'lp'


def get_hist(a, b, feature, sizes):
    sizes = tuple(sizes)
    return [all_histograms(s, feature, sizes) for s in (a, b, a & b)]


def self_test(*, include_branches=False):
    rng = np.random.default_rng(19811)
    checks = points = 0
    branches = dict.fromkeys(SOLVER_BRANCHES, 0)
    for it in range(24):
        a, b = ({int(x) for x in rng.choice(9, size=int(rng.integers(3, 7)), replace=False)}
                for _ in range(2))
        f = {v: int(rng.integers(0, 4)) for v in a | b}
        if it % 5 == 0:
            f = {v: 1 for v in a | b}
        for k in (1, 2, 3):
            ha, hb, hc = (h[k] for h in get_hist(a, b, f, [k]))
            for neighbors, hist in ((a, ha), (b, hb), (a & b, hc)):
                enumerated = Counter(sum(f[v] for v in s) for s in itertools.combinations(neighbors, k))
                assert enumerated == hist
            e = endpoints(ha, hb, hc, k)
            group = grouped_problem(ha, hb, hc, k)
            direct = frontier(a, b, k, f, GRID, check_free=True)
            assert abs(e['free_copy'] - direct[0]['free_copy']) < 1e-8
            for row in direct:
                cost, _, branch = solve_group_with_branch(group, row['rho'] * e['max_copy'])
                branches[branch] += 1
                assert abs(cost-row['lp_var']) < 1e-8
                points += 1
            checks += 1
    result = dict(toy_neighborhoods=checks, checked_grid_values=points)
    if include_branches:
        result['branch_counts'] = branches
    return result


def compare(case, old, new, feature, validate):
    name, encoding, node, k = (case[key] for key in ('dataset','encoding','node','k'))
    a, b = old[node], new[node]
    started = perf_counter()
    ha, hb, hc = (h[k] for h in get_hist(a, b, feature, [k]))
    problem = grouped_problem(ha, hb, hc, k)
    group_build = perf_counter() - started
    started = perf_counter()
    compressed = [solve_group(problem, rho * case['max_copy']) for rho in GRID]
    group_solve = perf_counter() - started
    direct_seconds = None
    if validate:
        started = perf_counter()
        direct = frontier(a, b, k, feature, GRID)
        direct_seconds = perf_counter() - started
    rows = []
    for idx, (cost, achieved) in enumerate(compressed):
        rho = GRID[idx]
        row = dict(dataset=name, encoding=encoding, node=node, k=k, rho=rho,
                   target=rho*case['max_copy'], group_var=cost, group_copy=achieved,
                   group_variables=len(problem[0]), batch_variables=case['support_old']*case['support_new'],
                   group_build_sec=group_build, group_five_solve_sec=group_solve)
        if idx == 0 or idx == len(GRID)-1:
            expected = case['min_var'] if idx == 0 else case['endpoint_var']
            if abs(cost-expected) > 5e-7 * max(1.0, expected):
                raise ArithmeticError(f'Score LP and exact endpoint differ: {row}, expected={expected}')
        if validate:
            d = direct[idx]
            error = abs(cost - d['lp_var'])
            if (error > 1e-7 * max(1., cost) or abs(d['free_copy']-case['free_copy']) > 1e-8
                    or abs(d['max_copy']-case['max_copy']) > 1e-8):
                raise ArithmeticError(f'Batch LP validation error: {row}, error={error}')
            row.update(batch_var=d['lp_var'], batch_copy=d['lp_copy'], abs_error=error,
                       batch_five_total_sec=direct_seconds)
        rows.append(row)
    return rows


def write_rows(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def dataset(path, args):
    started = perf_counter()
    snapshots, meta = load_snapshots(path, args.seed)
    _, old, new = next(s for s in snapshots if s[0] == 'temporal_halves')
    nodes = sorted(old.keys() & new.keys())
    vertices = {v for graph in (old,new) for nbrs in graph.values() for v in nbrs}
    out_degree = {v: len(old.get(v, ())) for v in vertices}
    features = {'log2_floor': {v: (deg+1).bit_length()-1 for v,deg in out_degree.items()},
                'cap31': {v: min(deg,31) for v,deg in out_degree.items()}}
    all_cases = []
    pair_rows = []
    high_rows = []
    for enc in ENCODINGS:
        results = []
        for node in nodes:
            a,b = old[node],new[node]
            limit = min(len(a),len(b))
            sizes = [k for k in args.k if k <= limit]
            if not sizes:
                continue
            hist = get_hist(a,b,features[enc],sizes)
            shared = len(a & b)
            for k in sizes:
                ha,hb,hc = (h[k] for h in hist)
                record = endpoints(ha,hb,hc,k)
                if (record['support_old'] != math.comb(len(a),k) or
                        record['support_new'] != math.comb(len(b),k) or
                        record['common_batches'] != math.comb(shared,k)):
                    raise ArithmeticError('Coefficient counts do not sum to known support')
                results.append(dict(dataset=path.name,encoding=enc,node=node,k=k,
                                    old_degree=len(a),new_degree=len(b),overlap=shared,
                                    stratum=stratum(len(a)-shared,shared,len(b)-shared),**record))
        all_cases.extend(results)
        def order(r):
            key = f"{args.seed}|{path.name}|{r['node']}|{r['k']}"
            return hashlib.sha256(key.encode()).digest()
        dynamic = [r for r in results if r['stratum'] != 'identical' and r['common_batches']]
        small = sorted((r for r in dynamic if max(r['support_old'],r['support_new'])<=36),
                       key=order)[:args.validation_nodes]
        big = sorted((r for r in dynamic if max(r['support_old'],r['support_new'])>36
                      and max(r['old_scores'],r['new_scores'])<=48),
                     key=order)[:args.large_nodes]
        for r in small:
            pair_rows.extend(compare(r,old,new,features[enc],True))
        for r in big:
            high_rows.extend(compare(r,old,new,features[enc],False))
    meta.update(eligible_counts={k:sum(min(len(old[n]),len(new[n]))>=k for n in nodes)
                                 for k in args.k},
                nodes_in_old_and_new=len(nodes),source_union=len(old.keys()|new.keys()),
                elapsed_sec=perf_counter()-started,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return all_cases,pair_rows,high_rows,meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,nargs='+')
    p.add_argument('--outdir',type=Path)
    p.add_argument('--k',type=int,nargs='+',default=[2,4,8])
    p.add_argument('--seed',type=int,default=1729)
    p.add_argument('--validation-nodes',type=int,default=35,help='Node/fanout pairs per encoding and graph')
    p.add_argument('--large-nodes',type=int,default=6)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    tests=self_test() if args.self_test else None
    if tests:
        print(json.dumps(tests),flush=True)
        if not args.data:
            return
    if not args.data or not args.outdir:
        p.error('Supply --data and --outdir for graph evaluation')
    args.outdir.mkdir(parents=True,exist_ok=True)
    metas={}
    rows,checks,large=[],[],[]
    for path in args.data:
        a,b,c,meta=dataset(path,args)
        rows.extend(a)
        checks.extend(b)
        large.extend(c)
        metas[path.name]=meta
        print(json.dumps({'dataset':path.name,'rows':len(a),'seconds':meta['elapsed_sec']}),flush=True)
    write_rows(args.outdir/'endpoints.csv',rows)
    write_rows(args.outdir/'comparisons.csv',checks)
    write_rows(args.outdir/'large_frontiers.csv',large)
    metadata=dict(k=args.k,seed=args.seed,validation_node_k_per_dataset_encoding=args.validation_nodes,
                  large_node_k_per_dataset_encoding=args.large_nodes,rho=GRID,encodings=ENCODINGS,
                  datasets=metas,self_test=tests,python=sys.version,platform=platform.platform(),
                  numpy=np.__version__,scipy=scipy.__version__,files={'endpoints':len(rows),
                  'comparisons':len(checks),'large_frontiers':len(large)})
    (args.outdir/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
