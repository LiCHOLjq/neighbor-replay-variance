"""Check integer inputs, translation invariance, small floors and archived objectives."""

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
from histograms import (SOLVER_BRANCHES, endpoints, get_hist, grouped_problem, self_test,
                        solve_group_with_branch)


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


def integer_input_checks():
    """Match both fanout-eight endpoints to an independent exact interval calculation."""
    a, b = set(range(20)), set(range(8)) | set(range(20, 32))
    shared = a & b
    feature = {v: 1 if v in shared else 0 if v in a else 2 for v in a | b}
    ha, hb, hc = (table[8] for table in get_hist(a, b, feature, [8]))
    expected = endpoints(ha, hb, hc, 8)
    cap = Fraction(1, math.comb(20, 8))
    for key, reserved in [('min_var_num', {}), ('endpoint_var_num', {8: cap})]:
        exact = residual_oracle(ha, hb, reserved, 8)
        if Fraction(expected[key], expected['var_den']) != exact:
            raise AssertionError((key, expected, exact))

    np_feature = {v: np.int64(f) for v, f in feature.items()}
    k = np.int64(8)
    with np.errstate(over='raise'):
        built = [table[8] for table in get_hist(a, b, np_feature, [k])]
        if any(type(x) is not int or type(n) is not int for h in built for x, n in h.items()):
            raise AssertionError('Histogram arithmetic retained fixed-width integers')
        external = [{np.int64(s): np.int64(n) for s, n in h.items()} for h in (ha, hb, hc)]
        for hist in (built, external):
            problem = grouped_problem(*hist, k)
            if endpoints(*hist, k) != expected or problem.endpoints != expected:
                raise AssertionError('Integer representation changed a variance endpoint')
            if any(type(x) is not int or type(n) is not int
                   for h in problem.histograms[:3] for x, n in h.items()):
                raise AssertionError('Grouped problem retained fixed-width integers')

        n = 10**9
        left, right = {0: n-1, 1: 1}, {1: 1, 2: n-1}
        problem = grouped_problem(left, right, {1: 1}, 1)
        target = Fraction(np.int64(1), np.int64(2*n))
        variance, actual, branch = solve_group_with_branch(problem, target)
        exact = residual_oracle(left, right, {1: Fraction(1, 2*n)}, 1)
        if (variance, actual, branch) != (float(exact), 1/(2*n), 'single'):
            raise AssertionError('Fixed-width Fraction changed the single-score solution')

    invalid = [('feature', get_hist, ({0}, {0}, {0: 1.5}, [1]))]
    for api in (endpoints, grouped_problem):
        invalid.extend([(api.__name__ + '.score', api, ({0.5: 1}, {0: 1}, {}, 1)),
                        (api.__name__ + '.count', api, ({0: 1}, {0: 1.5}, {}, 1)),
                        (api.__name__ + '.fanout', api, ({0: 1}, {0: 1}, {}, 1.0))])
    for label, call, args in invalid:
        try:
            call(*args)
        except TypeError as exc:
            if 'integer' not in str(exc):
                raise
        else:
            raise AssertionError(f'Accepted noninteger input for {label}')
    return dict(fanout=8, neighbors_per_side=20, shared_neighbors=8,
                matched_inputs=['int', 'int64 features', 'int64 histograms'],
                min_var=expected['min_var'], endpoint_var=expected['endpoint_var'],
                int64_fraction=dict(target=1/(2*n), variance=variance, actual_replay=actual,
                                    branch=branch),
                rejected_noninteger_inputs=[label for label, _, _ in invalid])


def translation_checks():
    """A common shift must leave the full cost vector and the interior solution intact."""
    rows = []
    for shift in (0, 2**53, 2**63-2, -2**100):
        hist = [{shift + x: 1 for x in scores} for scores in ((0, 1, 2), (1, 2, 3), (1, 2))]
        problem = grouped_problem(*hist, 1)
        if not shift:
            baseline = problem
        if problem.endpoints != baseline.endpoints or not np.array_equal(problem[0], baseline[0]):
            raise AssertionError(f'Common shift changed costs or endpoints at {shift}')
        variance, replay, branch = solve_group_with_branch(problem, Fraction(1, 3))
        if (branch != 'lp' or not math.isclose(variance, 2/3, rel_tol=1e-12)
                or not math.isclose(replay, 1/3, rel_tol=1e-12)):
            raise AssertionError((shift, variance, replay, branch))
        rows.append(dict(shift=shift, target=1/3, variance=variance, actual_replay=replay,
                         branch=branch))
    return rows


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
            variance, actual, branch = solve_group_with_branch(problem, target)
            if not math.isclose(variance, expected, rel_tol=1e-7, abs_tol=0):
                raise AssertionError((name, quarter, expected, variance))
            if actual < float(target) * (1 - 1e-7):
                raise AssertionError((name, quarter, target, actual))
            out.append(dict(case=name, quarter=quarter, target=float(target), branch=branch,
                            actual_replay=actual, variance=variance, oracle_variance=expected))
    return out


def verify_archived(data_dir, results_dir):
    cases = defaultdict(list)
    references = {'comparisons.csv': 'batch_var', 'large_frontiers.csv': 'group_var'}
    branches = {name: dict.fromkeys(SOLVER_BRANCHES, 0) for name in references}
    branch_errors = {name: dict.fromkeys(SOLVER_BRANCHES, 0.) for name in references}
    for filename in references:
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
            value, achieved, branch = solve_group_with_branch(problem, target)
            ref = float(row[references[filename]])
            error = abs(value-ref)
            if error > 1e-7*max(1., abs(ref)) or achieved < target*(1-1e-7):
                raise AssertionError((key, row['rho'], target, achieved, value, ref))
            counts[filename] += 1
            branches[filename][branch] += 1
            branch_errors[filename][branch] = max(branch_errors[filename][branch], error)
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
            value, achieved, branch = solve_group_with_branch(problem, target)
            if achieved < target*(1-1e-7) or not previous <= value <= e['endpoint_var']:
                raise AssertionError((encoding, target, achieved, previous, value))
            tiny.append(dict(encoding=encoding, quarter=quarter, target=target, branch=branch,
                             actual_replay=achieved, variance=value))
            previous = value
    return {'archived_floors': dict(counts), 'reference_columns': references,
            'branch_counts': branches, 'max_abs_variance_error': dict(errors),
            'max_abs_variance_error_by_branch': branch_errors,
            'mathoverflow_vertex_3684_fanout_8': tiny}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'inputs')
    parser.add_argument('--results-dir', type=Path, default=ROOT/'results/hist')
    parser.add_argument('--out', type=Path, help='Write the JSON report to this file.')
    args = parser.parse_args()
    report = dict(environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
                  original_synthetic=self_test(include_branches=True), ordered_histogram_regression=True,
                  integer_inputs=integer_input_checks(), common_shifts=translation_checks(),
                  small_floor_cases=focused_checks(), **verify_archived(args.data_dir, args.results_dir))
    result = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding='utf-8', newline='\n')
    else:
        print(result, end='')
