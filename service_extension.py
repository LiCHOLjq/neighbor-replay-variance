"""Nesting law, plan size, and paired service measurements at two replay floors.

Run from this directory with python -B service_extension.py. Uses only the saved
plans and frontier values. The original full-replay plans are reused unchanged
for the online comparison. Repeated construction timings use sorted IDs on both
sides, which fixes the order of token enumeration but may break ties differently.
"""
import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import platform
import random
import statistics as stats
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from time import perf_counter_ns

import serve  # Sets numerical thread counts before importing SciPy.
import joint

PATHS = {'one': (1,), 'two': (2,), 'joint': (1, 2)}
TARGET = {'one': 'first', 'two': 'second', 'joint': 'joint'}
ARMS = tuple(itertools.product(('full', 'half'), ('separate', 'joint')))
METRICS = ('sample_us', 'forward_us', 'total_us', 'hit1', 'hit2', 'saved_fraction',
           'nested_fraction', 'output_error')
ROOT = Path('results')


def panel_input(r):
    a, b = (dict(r[k]) for k in ('A', 'B'))
    mu = Q(sum(b.values()), len(b)) - Q(sum(a.values()), len(a))
    return (tuple(sorted(a)), tuple(sorted(b))), a.keys() & b.keys(), a | b, mu


def path_dimensions(pair, common, scores, kind):
    """Positive supply cells before masks, and cells allowed at full replay."""
    lengths = PATHS[kind]
    large, small = sorted(pair, key=len, reverse=True)
    lhs, rhs = [joint.dist(s, common, scores, lengths, True) for s in (large, small)]
    # Each all-common prefix on the larger side forces a matching mark.
    def marks(path):
        return [joint.signature(path, k)[1] for k in lengths]
    x, y = [list(map(marks, table)) for table in (lhs, rhs)]
    allowed = sum(all(not a or a == b for a, b in zip(i, j)) for i in x for j in y)
    return {'larger_rows': len(lhs), 'smaller_rows': len(rhs),
            'pre_mask': len(lhs) * len(rhs), 'allowed': allowed}


def exact_nesting(record):
    """Integrate labels using shared permutations within score buckets.

    Given one pair of singleton tokens and one pair of doubleton paths, let
    a and b count occurrences of the corresponding singleton buckets in the
    left and right doubleton. Distinct singleton buckets give independent
    matches. In a common bucket of size m, the singletons coincide and there
    are exactly min(a,b) eligible IDs because the doubletons consume prefixes
    of one common order for that bucket. The two sampler calls are independent.
    """
    (aa, bb), common, f, _ = panel_input(record)
    size = Counter((2 if i in common else j, f[i])
                   for j, ids in enumerate((aa, bb)) for i in ids
                   if j == 0 or i not in common)
    a, b = len(aa), len(bb)

    def rational_paths(key, k):
        den = math.lcm(math.perm(a, k), math.perm(b, k))
        out = []
        marginals = [Counter(), Counter()]
        for x, y, w in record[key]:
            mass = Q(round(w * den), den)
            assert mass > 0 and abs(float(mass) - w) < 1e-12
            counts = []
            for side, path in enumerate((x, y)):
                counts.append(Counter((2 if c else side, score) for c, score in path))
                marginals[side][tuple(map(tuple, path))] += mass
            out.append((*counts, mass))
        for ids, law in zip((aa, bb), marginals):
            target = joint.dist(ids, common, f, (k,), True)
            assert law == {z: Q(n, math.perm(len(ids), k)) for z, n in target.items()}
        return out

    one, two = rational_paths('one', 1), rational_paths('two', 2)
    nested = left = right = Q()
    for x, y, w in one:
        i, j = next(iter(x)), next(iter(y))
        for u, v, t in two:
            l, r = Q(u[i], size[i]), Q(v[j], size[j])
            left += w*t*l
            right += w*t*r
            nested += w*t*(min(l, r) if i == j else l*r)
    assert (left, right) == (Q(2, a), Q(2, b))
    return nested, left*right


def diagnostics(records):
    detail = []
    for r in records:
        x, y = exact_nesting(r)
        state = panel_input(r)
        sizes = {k: path_dimensions(*state[:3], k) for k in PATHS}
        assert sizes['joint']['pre_mask'] == sizes['two']['pre_mask']
        assert sizes['joint']['allowed'] <= sizes['two']['allowed']
        detail.append(dict(dataset=r['dataset'], node=r['node'],
                           exact_nesting=str(x), product=str(y), sizes=sizes))
    exact = stats.mean(Q(d['exact_nesting']) for d in detail)
    product = stats.mean(Q(d['product']) for d in detail)
    counts = {k: {s: sum(d['sizes'][k][s] for d in detail)
                  for s in ('pre_mask', 'allowed')} for k in PATHS}
    return {'full_separate_nesting': float(exact), 'exact': str(exact),
            'product_of_side_probabilities': float(product),
            'cells_total': counts, 'joint_fewer_allowed_than_two': sum(
                r['sizes']['joint']['allowed'] < r['sizes']['two']['allowed']
                for r in detail), 'targets': detail}


def construct(state, kind, floor, target):
    pair, common, f, mu = state
    lengths = PATHS[kind]
    t = perf_counter_ns()
    a, b = [joint.dist(s, common, f, lengths, True) for s in pair]
    value, paths, _ = joint.program(a, b, lengths, mu, [floor] * len(lengths), True)
    assert abs(float(value) - float(target[TARGET[kind]])) < 1e-9
    ms = (perf_counter_ns() - t) / 1e6
    return ms, paths


def offline(records, reference, seed):
    """Warm the solver, then balance all six orders over twelve complete passes."""
    states = [panel_input(r) for r in records]
    keys = [(r['dataset'], r['node']) for r in records]
    trials = []
    orders = list(itertools.permutations(PATHS))
    rng = random.Random(serve.seed_for(seed, 'setup'))
    schedules = [rng.sample(orders, 6) + rng.sample(orders, 6) for _ in records]
    for kind in PATHS:
        construct(states[0], kind, 1, reference[(*keys[0], 1)])
    for rep in range(12):
        times = Counter()
        for i in rng.sample(range(len(records)), len(records)):
            for kind in schedules[i][rep]:
                dt, _ = construct(states[i], kind, 1, reference[(*keys[i], 1)])
                times[kind] += dt
        times['separate'] = times['one'] + times['two']
        trials.append(times)
    medians = {k: stats.median(t[k] for t in trials) for k in trials[0]}
    old = {k: math.fsum(r[k+'_ms'] for r in records) for k in PATHS}
    old['separate'] = old['one'] + old['two']
    half = []
    for r, state, key in zip(records, states, keys):
        row = {k: r[k] for k in ('dataset', 'node', 'A', 'B')}
        for kind in PATHS:
            _, row[kind] = construct(state, kind, .5, reference[(*key, .5)])
        full_hits, full_tv = serve.audit_record(r)
        half_hits, half_tv = serve.audit_record(row)
        assert max(full_tv, half_tv) < 1e-10
        for method in ('joint', 'separate'):
            for h, cap in zip(half_hits[method], full_hits[method]):
                assert cap/2 - 1e-10 <= h <= cap + 1e-10
        half.append(row)
    return half, {'original_summed_ms': old, 'repeat_total_ms': trials,
                  'repeat_median_ms': medians,
                  'joint_faster_passes': sum(t['joint'] < t['separate'] for t in trials)}


def estimate(rows):
    return {'mean': stats.mean(rows), 'ci95': serve.interval(rows)}


def online(panel, seed, blocks, draws, width):
    """Interleave all four method-floor arms within each randomized block."""
    records = panel['full']
    op = serve.Operator(records, seed, width)
    n = len(records)
    mu = stats.mean(op.reference(r, *q)[1] for r in records for q in serve.REQUESTS)
    index, expected = {}, {}
    checks = 0
    for floor, rs in panel.items():
        assert [panel_input(r) for r in rs] == [panel_input(r) for r in records]
        expected[floor] = [serve.audit_record(r)[0] for r in rs]
        samplers = {m: [serve.sampler(r, m) for r in rs] for m in ('joint', 'separate')}
        checks += serve.check_cache(rs, op, samplers, seed)
        for method, tables in samplers.items():
            index[floor, method] = tables
    hist = {a: [[Counter() for _ in serve.REQUESTS] for _ in records] for a in ARMS}
    sums = {a: [[0.] * 4 for _ in records] for a in ARMS}
    samples = {a: [] for a in ARMS}
    gc.collect()
    for i in range(blocks):
        scheduler = random.Random(serve.seed_for(seed, 'floor-block', i))
        order = scheduler.sample(range(n), n)
        for rank, a in enumerate(scheduler.sample(ARMS, len(ARMS))):
            rng = random.Random(serve.seed_for(seed, 'floor-draws', i, *a))
            result = serve.run_block(panel[a[0]], op, index[a], order, draws, rng,
                                     hist[a], sums[a])
            result.update(block=i, rank=rank, output_error=result['output_mean'] - mu)
            samples[a].append(result)
    results = {}
    for floor in panel:
        results[floor] = {}
        for method in ('separate', 'joint'):
            rows = samples[floor, method]
            summary = {k: estimate([x[k] for x in rows]) for k in METRICS}
            summary['expected_hit'] = [stats.mean(x[method][k] for x in expected[floor])
                                       for k in (0, 1)]
            summary['blocks'] = rows
            results[floor][method] = summary
        pairs = list(zip(samples[floor, 'joint'], samples[floor, 'separate']))
        results[floor]['joint_minus_separate'] = {
            k: estimate([x[k]-y[k] for x, y in pairs]) for k in METRICS}
    return results, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'service_extension.json')
    args = parser.parse_args()
    raw = (ROOT/'plans.json').read_bytes()
    panel = json.loads(raw)
    serve.require_original_ids(panel)
    cfg = json.loads((ROOT/'service.json').read_text())['config']
    assert len(panel) == cfg['targets'] == 48
    assert cfg['plans_sha256'] == hashlib.sha256(raw).hexdigest()
    with (ROOT/'frontiers.csv').open() as csvfile:
        ref = {(r['graph'], int(r['node']), float(r['r1'])): r
               for r in csv.DictReader(csvfile)
               if r['r1'] == r['r2'] and r['direction'] == 'in'
               and r['score'] == 'log' and r['k2'] == '2'}
    details = diagnostics(panel)
    seed = cfg['seed']
    half, setup = offline(panel, ref, seed)
    results, checks = online({'full': panel, 'half': half}, seed, cfg['blocks'],
                             cfg['draws_per_block_per_target'], cfg['width'])
    run = {k: cfg[k] for k in ('targets', 'seed', 'blocks', 'width', 'plans_sha256',
                              'draws_per_block_per_target', 'batch_draws_per_method')}
    run.update(python=platform.python_version(), numpy=serve.np.__version__,
               scipy=serve.scipy.__version__, numerical_threads_requested=1,
               warmup_checks=checks, setup_repetitions=12)
    metadata = {
        'setup': 'Full-floor construction only. Twelve randomized warmed passes balanced over the six solver orders per target. Excludes sampler index initialization. Original times are sums under the original parallel run.',
        'nesting': 'Full-floor separate policy. Exact rational integration over retrieved plans. Product is the average of 4/(ab) ignoring dependence between snapshots.',
        'online': 'One session. Identical operator and targets to the main service panel. New block permutations and independent RNG streams. Full uses original plans, half uses sorted ID order and both floors at half the target ceilings.',
        'summary': 'Pointwise 95% Student intervals over blocks. Contrasts are joint minus separate within block. Times are microseconds per four-request draw. Hit, saving and nesting rates are proportions.',
    }
    result = dict(config=run, definitions=metadata, nesting=details, setup=setup,
                  online=results, half_plans=half)
    args.out.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')
    print('Full nesting and side product:', details['full_separate_nesting'],
          details['product_of_side_probabilities'])
    print('Path-cell totals:', details['cells_total'])
    print('Median construction ms:', setup['repeat_median_ms'])
    for name, x in results.items():
        print(name, x['joint_minus_separate']['total_us'])


if __name__ == '__main__':
    main()
