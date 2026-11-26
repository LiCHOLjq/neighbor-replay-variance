"""Regression checks for score transport at small replay probabilities."""

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import load_snapshots
from histograms import endpoints, get_hist, grouped_problem, self_test, solve_group


def residual_oracle(ha, hb, reserved, k):
    """Independent interval-intersection sum for a specified exact reservation."""
    def intervals(hist):
        total = sum(hist.values())
        edge = 0
        spans = []
        for s, count in sorted(hist.items()):
            mass = Fraction(count, total) - reserved.get(s, 0)
            spans.append((s, edge, edge + mass))
            edge += mass
        return spans

    first = second = 0
    for s, lo, hi in intervals(ha):
        for t, low, high in intervals(hb):
            mass = max(0, min(hi, high) - max(lo, low))
            d = Fraction(t - s, k)
            first += mass * d
            second += mass * d**2
    return second - first**2


def focused_checks():
    if endpoints({1: 1, 0: 1}, {0: 1, 1: 1}, {}, 1)['min_var_num'] != 0:
        raise AssertionError('Dictionary insertion order changed a transport endpoint')
    n = 10**9
    cases = [('one shared score, fanout one', 1, {0: n-1, 1: 1}, {1: 1, 2: n-1}, {1: 1})]
    for degree in (50, 55):
        a = set(range(degree))
        b = set(range(8)) | set(range(degree, 2*degree-8))
        f = {v: 1 if v in a & b else 0 if v in a else 2 for v in a | b}
        ha, hb, hc = (h[8] for h in get_hist(a, b, f, [8]))
        cases.append((f'{degree} neighbors, fanout eight', 8, ha, hb, hc))
    # Reflection s -> 3-s and exchange of sides swaps the two shared
    # scores. Averaging a plan and its reflection yields an optimum
    # reserving half the required probability at each score.
    cases.append(('two symmetric shared scores', 1, {0: n-2, 1: 1, 2: 1},
                  {1: 1, 2: 1, 3: n-2}, {1: 1, 2: 1}))
    out = []
    for name, k, ha, hb, hc in cases:
        problem = grouped_problem(ha, hb, hc, k)
        cap = Fraction(sum(hc.values()), max(sum(ha.values()), sum(hb.values())))
        for quarter in (1, 2, 3):
            target = cap * quarter / 4
            reserved = {s: target / len(hc) for s in hc}
            expected = float(residual_oracle(ha, hb, reserved, k))
            variance, actual = solve_group(problem, target)
            if not math.isclose(variance, expected, rel_tol=1e-7, abs_tol=0):
                raise AssertionError((name, quarter, expected, variance))
            if actual < float(target) * (1 - 1e-7):
                raise AssertionError((name, quarter, target, actual))
            out.append(dict(case=name, quarter=quarter, target=float(target),
                            actual_replay=actual, variance=variance, oracle_variance=expected))
    return out


def verify_archived(data_dir, results_dir):
    cases = defaultdict(list)
    for filename in ('comparisons.csv', 'large_frontiers.csv'):
        with (results_dir / filename).open(newline='', encoding='utf-8') as file:
            for row in csv.DictReader(file):
                key = row['dataset'], row['encoding'], int(row['node']), int(row['k'])
                cases[key].append((filename, row))
    graphs = {}
    for dataset in sorted({key[0] for key in cases}):
        snapshots, _ = load_snapshots(data_dir / dataset, 0)
        _, old, new = next(item for item in snapshots if item[0] == 'temporal_halves')
        degrees = {v: len(values) for v, values in old.items()}
        vertices = {v for graph in (old, new) for values in graph.values() for v in values}
        features = {'cap31': {v: min(31, degrees.get(v, 0)) for v in vertices},
                    'log2_floor': {v: (1 + degrees.get(v, 0)).bit_length()-1 for v in vertices}}
        graphs[dataset] = old, new, features
    counts = defaultdict(int)
    errors = defaultdict(float)
    def build(key):
        dataset, encoding, node, k = key
        a, b, features = graphs[dataset]
        return grouped_problem(*(h[k] for h in get_hist(a[node], b[node], features[encoding], [k])), k)

    for key, records in cases.items():
        problem = build(key)
        for filename, row in records:
            target = float(row['target'])
            value, achieved = solve_group(problem, target)
            ref = float(row.get('batch_var', row['group_var']))
            error = abs(value-ref)
            if error > 1e-7*max(1., abs(ref)) or achieved < target*(1-1e-7):
                raise AssertionError((key, row['rho'], target, achieved, value, ref))
            counts[filename] += 1
            errors[filename] = max(errors[filename], error)
    if counts != {'comparisons.csv': 710, 'large_frontiers.csv': 180}:
        raise AssertionError(dict(counts))
    tiny = []
    for encoding in ('cap31', 'log2_floor'):
        problem = build(('sx-mathoverflow-a2q.txt.gz', encoding, 3684, 8))
        e = problem.endpoints
        if not 0 < e['max_copy'] < 1e-9 or e['common_id_scores'] < 2:
            raise AssertionError('Real small-floor regression case changed')
        previous = e['min_var']
        for quarter in (1, 2, 3):
            target = e['max_copy'] * quarter / 4
            value, achieved = solve_group(problem, target)
            if achieved < target*(1-1e-7) or not previous <= value <= e['endpoint_var']:
                raise AssertionError((encoding, target, achieved, previous, value))
            tiny.append(dict(encoding=encoding, quarter=quarter, target=target,
                             actual_replay=achieved, variance=value))
            previous = value
    return {'archived_floors': dict(counts), 'max_abs_variance_error': dict(errors),
            'mathoverflow_vertex_3684_fanout_8': tiny}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'inputs')
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results/hist')
    parser.add_argument('--out', type=Path, help='Write the JSON report to this file.')
    args = parser.parse_args()
    report = dict(environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
                  original_synthetic=self_test(), ordered_histogram_regression=True,
                  small_floor_cases=focused_checks(), **verify_archived(args.data_dir, args.results_dir))
    result = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding='utf-8')
    else:
        print(result, end='')
