"""Recompute extended tables and checks from the three streams and saved experiments.

Run from the supplement with assertions enabled. Only results/revision_audit.json
is written. Rates tagged pct are multiplied by 100. The sign calculations are
reference probabilities for independent fair signs, not population inference.
"""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, fsum, prod
from pathlib import Path
from statistics import fmean, median, pstdev

import numpy as np
from report import P, FLOORS, close, interval, key, mean, read, table
from joint import dist
from twolayer import INPUTS, lift, native_hidden, require_original_ids
from validate import sorted_endpoint, sum_histogram


def describe(values):
    v = list(values)
    return dict(n=len(v), minimum=min(v), median=median(v), maximum=max(v), mean=fmean(v))


def sample_stream(directory, name):
    file, digest = INPUTS[name]
    path = directory / file
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Input hash mismatch for {file}")
    with gzip.open(path, "rt") as stream:
        edges = [tuple(map(int, line.split()[:3])) for line in stream
                 if line.strip() and not line.startswith(("#", "%"))]
    raw = {i for a, b, _ in edges for i in (a, b)}
    cutoff = median(t for a, b, t in edges if a != b)
    graphs = ({}, {})
    nonloop = set()
    for a, b, t in edges:
        if a != b:
            graphs[int(t >= cutoff)].setdefault(b, set()).add(a)
            nonloop.update((a, b))
    A, B = graphs
    both = A.keys() & B.keys()
    changed = {u for u in both if A[u] != B[u]}
    selected = {u for u in changed if len(A[u] & B[u]) >= 2}
    funnel = dict(all_vertices=len(raw), nonloop_vertices=len(nonloop),
                  incoming_both=len(both), changed=len(changed), selected=len(selected),
                  selected_pct_of_all=100 * len(selected) / len(raw),
                  selected_pct_of_changed=100 * len(selected) / len(changed))
    return graphs, selected, funnel


def theorem_tests(A, B, f, counter, row):
    # Structural indications for lengths 1 and 2. The rank criterion itself
    # requires zero floors. Count each condition separately and cumulatively.
    same = len(A) == len(B)
    interior = min(len(A), len(B)) > 2
    singles = [len({f[v] for v in X}) == len(X) for X in (A, B)]
    pairs = [len(sum_histogram(X, f, 2)) == comb(len(X), 2) for X in (A, B)]
    counter.update(dict(equal=same, both_above_two=interior,
                        singles_A=singles[0], singles_B=singles[1], singles_both=all(singles),
                        pairs_A=pairs[0], pairs_B=pairs[1], pairs_both=all(pairs),
                        equal_and_interior=same and interior, equal_and_singles=same and all(singles),
                        equal_and_pairs=same and all(pairs),
                        equal_interior_singles=same and interior and all(singles),
                        all_structural=same and interior and all(singles) and all(pairs)))
    if same and interior and all(singles) and all(pairs):
        def ordering(X):
            ranks = sorted(f[i] for i in X)
            return sorted(combinations(range(len(X)), 2), key=lambda p: ranks[p[0]]+ranks[p[1]])
        assert (ordering(A) == ordering(B)) == (F(row['exact_gap']) == 0)
        counter["compatible_at_zero"] += int(F(row["exact_gap"]) == 0)


def support(A, B, f, row):
    C = A & B
    q = len({f[v] for v in C})
    def bound(X):
        width = max(f[v] for v in X) - min(f[v] for v in X)
        return prod(comb(k + q - 1, q - 1) + k * width + 1 for k in (1, 2))
    sides = [len(dist(X, C, f, [1, 2])) for X in (A, B)]
    assert prod(sides) == int(row['cells'])
    r = [size/bound(X) for size, X in zip(sides, (A, B))]
    assert all(0 < x <= 1 for x in r)
    return r, [size/bound(A | B) for size in sides]


def summarize_panel(rows):
    sep, j = mean(rows, "sep"), mean(rows, "joint")
    gap = mean(rows, "gap")
    strict = sum(int(r["strict"]) for r in rows)
    return dict(n=len(rows), strict=strict, strict_pct=100*strict/len(rows),
                separate=sep, joint=j, mean_gap=gap, pooled_excess_pct=100*gap/sep)


def main_panel(directory):
    rows = table("frontiers")
    scenarios = defaultdict(list)
    for r in rows:
        t = (r['direction'], r['score'], int(r['k1']), int(r['k2']))
        ratios = (float(r["r1"]), float(r["r2"]))
        scenarios[t, ratios].append(r)
    main = ("in", "log", 1, 2)
    full = scenarios[main, (1, 1)]
    data = {key(r): r for r in full}
    zero = {key(r): r for r in scenarios[main, (0, 0)]}
    variants = {str(t): len(case) for (t, pair), case in scenarios.items() if pair == (1, 1)}
    assert sum(variants.values())*len(FLOORS) == len(rows)
    assert all({key(r) for r in val} == {key(r) for r in scenarios[t, (1, 1)]}
               for (t, pair), val in scenarios.items())
    controls = {key(r): r for r in table("controls")}
    proj = {key(r): r for r in table("projection")}
    assert data.keys() == controls.keys() == proj.keys() == zero.keys()
    graphs, funnel, theorem, bounds, exceptions = {}, {}, {}, [], []
    comparison = Counter()
    for g in INPUTS:
        graphs[g], panel, funnel[g] = sample_stream(directory, g)
        assert panel == {u for h, u in data if h == g}
        old, new = graphs[g]
        theorem[g] = Counter()
        for u in sorted(panel):
            y = (g, u)
            row = data[y]
            A, B = old[u], new[u]
            C = A & B
            a, b, c = len(A), len(B), len(C)
            assert (a, b, c) == tuple(int(row[x]) for x in "abc")
            f = {v: (len(old.get(v, ())) + 1).bit_length() - 1 for v in A | B}
            theorem_tests(A, B, f, theorem[g], zero[y])
            bounds.append(support(A, B, f, row))
            # Rebuild exact joint values from two sorted endpoint values and
            # the stored rational difference, avoiding ties induced by rounding.
            sep = sum(sorted_endpoint(A, B, f, k, True) for k in (1, 2))
            j = sep + F(row["exact_gap"])
            close(j, row["joint"])
            injection = F(proj[y]['exact'])
            priority = sum(F(controls[y][f'prio{k}']) for k in (1, 2))
            for name, value in (('injection', injection), ('joint', j)):
                comparison[name + ('_lower' if value < priority else '_equal'
                                   if value == priority else '_higher')] += 1
            comparison["replay_equal" if c == min(a, b) else "replay_higher"] += 1
            if j > priority:
                exceptions.append(dict(graph=g, node=u, a=a, b=b, c=c, joint=str(j),
                                       gap=row['exact_gap'], priority=str(priority),
                                       common=sorted(f[v] for v in C),
                                       private_A=sorted(f[v] for v in A-C),
                                       private_B=sorted(f[v] for v in B-C)))
    theorem["all"] = {k: sum(theorem[g][k] for g in INPUTS) for k in sorted(set().union(*theorem.values()))}
    support_stats = {}
    for i, name in enumerate(("side_width", "union_width")):
        pairs = [v[i] for v in bounds]
        support_stats[name] = dict(A=describe(v[0] for v in pairs), B=describe(v[1] for v in pairs),
                                   sides=describe(x for v in pairs for x in v),
                                   matrix=describe(prod(v) for v in pairs))
    groups = {}
    for g in (*INPUTS, "all"):
        pool = [r for r in full if g == 'all' or r["graph"] == g]
        record = summarize_panel(pool)
        for method, ref in (("projection", proj), ("independent", controls), ("priority", controls)):
            record[method] = mean([ref[key(r)] for r in pool], method)
        for k in (1, 2):
            record[f"ceiling{k}_pct"] = 100*fmean(comb(int(r['c']), k)/comb(max(int(r['a']),int(r['b'])), k)
                                                  for r in pool)
        record["larger_degree"] = describe(max(int(r['a']), int(r['b'])) for r in pool)
        groups[g] = record
    comparison['injection_reduction_pct'] = 100*(1-groups['all']['projection']/groups['all']['priority'])
    split = {name: summarize_panel([r for r in full if (r['a']==r['b']) == choice])
             for name, choice in (('equal', True), ('unequal', False))}
    split["equal_subpanel_share_pct"] = 100*split["equal"]["n"]/len(full)
    split["equal_excess_vs_pooled_pct"] = 100*(split['equal']['pooled_excess_pct'] /
                                              groups['all']['pooled_excess_pct'] - 1)
    split["min_degree_two"] = sum(min(int(r['a']), int(r['b'])) == 2 for r in full)
    by_degree = {}
    for low, high in ((2, 10), (11, 30), (31, 100), (101, float('inf'))):
        by_degree[str((low, high))] = summarize_panel(
            [r for r in full if low <= max(int(r['a']), int(r['b'])) <= high])
    settings = {str(floor): summarize_panel(scenarios[main, floor]) for floor in FLOORS}
    off, on = settings[str((0, 0))], settings[str((1, 1))]
    replay = on['joint'] - off['joint']
    nesting = on['mean_gap']
    total = on['joint'] - off['separate']
    close(replay + off['mean_gap'], total)
    close((on['separate'] - off['separate']) + nesting, total)
    prices = dict(replay=replay, replay_vs_joint_zero_pct=100*replay/off['joint'],
                  nesting=nesting, nesting_vs_separate_full_pct=100*nesting/on['separate'],
                  total=total, total_vs_separate_zero_pct=100*total/off['separate'],
                  nesting_share_total_pct=100*nesting/total, nesting_vs_replay_pct=100*nesting/replay,
                  replay_on_separate=on['separate']-off['separate'], nesting_at_zero=off['mean_gap'])
    log = [r for r in full if max(int(r['a']), int(r['b'])) <= 12]
    cap = scenarios[("in", "cap", 1, 2), (1, 1)]
    assert {key(r) for r in log} == {key(r) for r in cap}
    pilot = next(r for r in scenarios[("out", "log", 1, 2), (1, 1)] if key(r) == ("CollegeMsg", 1032))
    scores = dict(log=summarize_panel(log), cap=summarize_panel(cap),
                  ratio_separate=mean(cap, 'sep')/mean(log, 'sep'), outgoing_1032=summarize_panel([pilot]))
    return dict(funnel=funnel, scenarios=variants, floor_rows=len(rows), graph=groups,
                floor_settings=settings, prices=prices, degree_split=split, degree_bands=by_degree,
                score_sensitivity=scores, theorem4=theorem, realized_over_bound=support_stats,
                vs_priority=comparison, joint_above_priority=exceptions), graphs, controls


def service_panel(plans):
    data = read("service")
    summaries = {x['method']: x for x in data['summary']}
    setup = {name: fsum(r[name+'_ms'] for r in plans) for name in ('one','two','joint')}
    # These timings count complete token paths for the service, not the
    # compressed trajectories used in the larger frontier calculation.
    setup['separate'] = setup['one'] + setup['two']
    rows = {}
    for method, blocks in data['blocks'].items():
        obj = summaries[method]
        metrics = {name: mean(blocks, name) for name in
                   ('hit1','hit2','nested_fraction','sample_us','forward_us','total_us')}
        for name, value in metrics.items():
            close(obj[name], value)
        removed = (metrics['hit1']+metrics['hit2'])/4
        close(removed, mean(blocks, 'saved_fraction'))
        def expected(k, plan):
            A, B = (dict(plan[x]).keys() for x in 'AB')
            den = {'independent': comb(len(A), k)*comb(len(B), k),
                   'priority': comb(len(A | B), k)}.get(method, comb(max(len(A),len(B)), k))
            return comb(len(A & B), k)/den
        predicted = [fmean(expected(k, r) for r in plans) for k in (1, 2)]
        for k, value in enumerate(predicted, 1):
            close(value, obj['expected_hit'+str(k)])
        build = setup.get(method, 0)
        rows[method] = dict(build_ms=build, index_ms=obj['init_ms'], setup_ms=build+obj['init_ms'],
                            index_B=obj['index_traced_bytes'], peak_extra_B=obj['peak_traced_bytes'],
                            expected_hits_pct=[100*h for h in predicted], expected_removed_pct=25*sum(predicted),
                            observed_removed_pct=100*removed, nested_pct=100*metrics.pop('nested_fraction'), **metrics)
    j, s, p, i = (rows[x] for x in ['joint','separate','priority','independent'])
    cap = j['expected_removed_pct']
    for r in rows.values():
        for prefix in ('expected','observed'):
            base = i[prefix+'_removed_pct']
            r[prefix+'_headroom_capture_pct'] = 100*(r[prefix+'_removed_pct']-base)/(cap-base)
    contrasts = {}
    for method in ('independent', 'priority', 'separate'):
        result = {}
        for field in ('sample_us','total_us','forward_us','hit1','hit2'):
            diff = [a[field]-b[field] for a,b in zip(data['blocks']['joint'], data['blocks'][method])]
            scale = 100 if field.startswith('hit') else 1
            name = field + ('_pp' if scale==100 else '')
            result[name] = fmean(diff)*scale
            result[name+'_ci95'] = [x*scale for x in interval(diff)]
        result['sampling_share_pct'] = 100*result['sample_us']/result['total_us']
        result['setup_diff_ms'] = j['setup_ms'] - rows[method]['setup_ms']
        contrasts[method] = result
    return dict(rows=rows, plan_ms=setup, joint_minus_other=contrasts, removed_ceiling_pct=cap,
                setup_reduction_vs_separate_pct=100*(1-j['setup_ms']/s['setup_ms']),
                index_reduction_vs_separate_pct=100*(1-j['index_B']/s['index_B']),
                extra_peak_diff_vs_separate_B=j['peak_extra_B']-s['peak_extra_B'],
                setup_ratio_vs_priority=j['setup_ms']/p['setup_ms'],
                index_ratio_vs_priority=j['index_B']/p['index_B'],
                amortization_vs_priority_draws=1000*(j['setup_ms']-p['setup_ms'])/(p['total_us']-j['total_us']))


def archived_cora():
    with np.load(P/'native_flags.npz', allow_pickle=False) as archive:
        flags = archive['native'].astype(float)
    assert flags.shape == (2, 2, 12, 4096, 2)
    panel = []
    for i, fan in enumerate(([8, 2], [2, 8])):
        for j, policy in enumerate(('uniform','enriched')):
            delta = flags[i, j, ..., 1] - flags[i, j, ..., 0]
            blocks = 100*delta.reshape(12,32,128).mean(axis=(0,2))
            lo, hi = interval(blocks)
            panel.append(dict(fanouts=fan, policy=policy, mean_pp=fmean(blocks),
                              t95_pp=[lo,hi], inside_one_pp=bool(-1<lo and hi<1)))
    return panel


def sign_reference(lower, higher):
    n = lower + higher
    tail = sum(comb(n, k) for k in range(min(lower, higher)+1))
    return min(F(1), F(2*tail, 2**n))


def two_layer_summary(two):
    paired = two['changes']
    requests = [r for r in two['requests'] if r['panel']=='same']
    result = []
    for role in ('r','u'):
        ab = defaultdict(dict)
        for r in requests:
            if r['role']==role:
                ab[r['dataset'],r['u'],r['snapshot']][r['fanouts'][0]]=r
        assert len(ab)==58
        for x in ab.values():
            close(x[1]['merged_shift'], -x[2]['merged_shift'])
            # Check eligibility and clipping on this panel rather than assuming
            # doubling at every degree (a degree-one root saturates).
            close(x[2]['exposure'], 2*x[1]['exposure'])
            for k, r in x.items():
                if r['exposure']:
                    close(r['exposure'], min(k, r['degree'])/r['degree'])
        for schedule in ([1, 2], [2, 1]):
            a = [x[schedule[0]] for x in ab.values()]
            b = [x for x in paired if x['role']==role and x['fanouts']==schedule]
            assert len(b)==29 and all(r['independent_variance']>0 for r in b)
            d = Counter(x['variance_direction'] for x in b)
            p = sign_reference(d[-1], d[1])
            original = mean(b, 'independent_variance')
            after = mean(b, 'paired_variance')
            rel = [100*(x['paired_variance']/x['independent_variance']-1) for x in b]
            worst = b[rel.index(max(rel))]
            tv, exposure = mean(a, 'merged_tv'), mean(a,'exposure')
            result.append(dict(role=role, fanouts=schedule, mean_shift=mean(a,'merged_shift'),
                               mean_tv=tv, mean_exposure=exposure, tv_over_exposure=tv/exposure,
                               lower=d[-1], equal=d[0], higher=d[1],
                               independent=original, paired=after,
                               pct_change_in_means=100*(after/original-1),
                               mean_per_target_pct_change=fmean(rel), largest_pct_change=max(rel),
                               largest_case=[worst['dataset'],worst['u']], sign_fraction=str(p),
                               sign_p=float(p), bonferroni_4_p=float(min(1,4*p))))
    return dict(results=result,
                sign_reference="Two-sided exact binomial tail, ties omitted. The hypothetical null "
                "has independent fair signs conditional on nonties. Graph neighborhoods can overlap. "
                "The fixed panel supplies no independent sampling basis for a population claim.",
                reversals=sum(x['variance_direction']>0 for x in paired), comparisons=len(paired))


def root_mechanisms(graphs, controls, plans, two):
    # Given both prefixes at u, the two snapshots' residual randomness is
    # independent. Thus covariance of outputs equals covariance of the two
    # conditional expectations. Recompute this covariance directly, replacing
    # each selected neighbor by its exact expected rectified hidden mean.
    changes = {(r['dataset'],r['u'],r['fanouts'][0]):r for r in two['changes'] if r['role']=='u'}
    cases = []
    for plan in plans:
        g, u = plan['dataset'], plan['node']
        if (g,u,1) not in changes:
            continue
        old, new = graphs[g]
        score = lambda v: (1+len(old.get(v, ()))).bit_length()-1
        A, B = old[u], new[u]
        atom, margins, _ = lift(plan, graphs[g], score)
        local = {v:score(v) for v in A | B}
        for k,h in ((1,2),(2,1)):
            actual = changes[g,u,k]
            def expected_hidden(graph):
                hidden = native_hidden(graph, lambda v: score(v)-3)
                return {v:sum(z*mass for z,mass in hidden(v,h).items())/2 for v in graph[u]}
            def cov(left, right):
                centered = []
                for values, paths in zip((left,right),margins):
                    pop = F(sum(values.values()),len(values))
                    centered.append({p:F(sum(values[v] for v in p[:k]),k)-pop for p in paths})
                return sum(w*centered[0][a]*centered[1][b] for (a,b),w in atom.items())
            raw = cov({v:local[v] for v in A}, {v:local[v] for v in B})
            hidden = cov(expected_hidden(old),expected_hidden(new))
            close(hidden, actual['covariance'])
            assert (hidden<0)-(hidden>0) == actual['variance_direction']
            ind = F(controls[g,u]['ind'+str(k)])
            cases.append(dict(graph=g, u=u, r=actual['r'], fanouts=[k,h], a=len(A), b=len(B),
                              c=len(A & B), ratio=max(len(A),len(B))/min(len(A),len(B)),
                              score_sd=pstdev(local.values()), local_cov=str(raw), hidden_cov=str(hidden),
                              local_independent=float(ind), local_paired=float(ind-2*raw),
                              local_improved=raw>0, output_worse=hidden<0))
    assert len(cases)==58
    def profile(items):
        mult = Counter((x['graph'],x['u']) for x in items)
        return dict(n=len(items), distinct_targets=len(mult), both_schedules=sum(v==2 for v in mult.values()),
                    graphs=Counter(x['graph'] for x in items),
                    improved_local=sum(x['local_improved'] for x in items),
                    **{k:describe(x[k] for x in items) for k in ('c','ratio','score_sd')})
    return dict(unit="Target and schedule with u as root. Ratio is larger over smaller degree. "
                "Score SD uses population dispersion across distinct IDs in the union.",
                worse=profile([x for x in cases if x['output_worse']]),
                other=profile([x for x in cases if not x['output_worse']]), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=P.parent/'inputs')
    parser.add_argument('--out', type=Path, default=P/'revision_audit.json')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Leave assertions enabled.')
    digest = hashlib.sha256((P/'plans.json').read_bytes()).hexdigest()
    two, plans = read('twolayer'), read('plans')
    require_original_ids(plans)
    assert digest == two['config']['plans_sha256'] == read('service')['config']['plans_sha256']
    panel, graphs, controls = main_panel(args.data)
    output = dict(networks=panel, service=service_panel(plans), cora=archived_cora(),
                  prediction=two_layer_summary(two), root_u=root_mechanisms(graphs, controls, plans, two))
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print('Extended audit complete:', args.out.name)


if __name__ == '__main__':
    main()
