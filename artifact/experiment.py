"""Paired fixed-fanout neighborhood sampling. Run --help for the data and outputs."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import platform
import sys
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import __version__ as scipy_version
from scipy.stats import hypergeom


DEFAULT_FILES = (
    "email-Eu-core-temporal.txt.gz", "CollegeMsg.txt.gz", "sx-mathoverflow-a2q.txt.gz",
    "email-Eu-core.txt.gz", "ca-GrQc.txt.gz", "Wiki-Vote.txt.gz",
)
METHODS = ("independent", "priority", "count")
STRATA = ("mixed", "old_subset", "new_subset", "identical", "disjoint")


def stable_seed(*items):
    return int.from_bytes(hashlib.sha256(repr(items).encode()).digest()[:8], "little")


def add_edge(graph, u, v, undirected=False):
    graph[u].add(v)
    if undirected:
        graph[v].add(u)


def load_snapshots(path: Path, seed: int):
    """Return [(variant, old adjacency, new adjacency), ...], source metadata."""
    name = path.name.lower()
    temporal = any(s in name for s in ("temporal", "collegemsg", "sx-mathoverflow"))
    undirected = "grqc" in name
    old, new = defaultdict(set), defaultdict(set)
    times = []
    nrows = loops = 0
    with gzip.open(path, "rt", encoding="ascii") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("#", "%")):
                continue
            vals = list(map(int, line.split()))
            u, v = vals[:2]
            nrows += 1
            if u == v:
                loops += 1
                continue
            if temporal:
                times.append(vals[2])
            else:
                add_edge(old, u, v, undirected)
    info = {"rows": nrows, "self_loops_removed": loops, "undirected": undirected,
            "temporal": temporal}
    if temporal:
        midpoint = float(np.median(times))
        info["median_timestamp"] = midpoint
        with gzip.open(path, "rt", encoding="ascii") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith(("#", "%")):
                    continue
                u, v, t = map(int, line.split()[:3])
                if u != v:
                    add_edge(old if t < midpoint else new, u, v)
        primary, control = "temporal_halves", "temporal_cumulative"
    else:
        full, old = old, defaultdict(set)
        # Generate one categorical edit per unique edge. Source ordering is fixed.
        rng = np.random.default_rng(stable_seed(seed, name, "edge-partition"))
        for u in sorted(full):
            for v in sorted(full[u]):
                if undirected and u > v:
                    continue
                z = rng.random()
                if z < 0.8:
                    add_edge(old, u, v, undirected)
                if z >= 0.2:
                    add_edge(new, u, v, undirected)
        primary, control = "static_simulated_edits", "static_cumulative"
    union = {u: old.get(u, set()) | new.get(u, set()) for u in old.keys() | new.keys()}
    info["old_arcs"] = sum(map(len, old.values()))
    info["new_arcs"] = sum(map(len, new.values()))
    return [(primary, old, new), (control, old, union)], info


def stratum(a, c, b):
    if c == 0:
        return "disjoint"
    if a == b == 0:
        return "identical"
    if a == 0:
        return "old_subset"
    if b == 0:
        return "new_subset"
    return "mixed"


@lru_cache(maxsize=100000)
def bottom_expected(a, c, b, k):
    """Expected shared items before either prefix reaches k in a random permutation."""
    if min(a, b) == 0:
        return k * c / max(a+c, b+c)
    if not c:
        return 0.0

    @lru_cache(None)
    def visit(i, h, j):
        if max(i+h, j+h) == k:
            return 0.0
        rem = a+b+c-i-h-j
        val = 0.
        if i < a:
            val += (a-i) * visit(i+1, h, j)
        if h < c:
            val += (c-h) * (1. + visit(i, h+1, j))
        if j < b:
            val += (b-j) * visit(i, h, j+1)
        return val / rem
    result = visit(0, 0, 0)
    visit.cache_clear()
    return result


def ordered_sample(rng, draws, n, cap):
    """Batched partial Fisher–Yates: reverse prior swaps to recover the item IDs."""
    k = min(n, cap)
    raw = rng.integers(n - np.arange(k), size=(draws, k)) if k else np.empty((draws, 0), int)
    chosen = raw.copy()
    for h in range(k-2, -1, -1):
        tail = chosen[:, h+1:]
        np.copyto(tail, n-1-h, where=tail == raw[:, h:h+1])
    return chosen


@lru_cache(maxsize=100000)
def cdf(n, c, k):
    # At the last index force the CDF to exactly one even with floating roundoff.
    qs = hypergeom.cdf(np.arange(min(k,c)+1), n, c, k)
    qs[-1] = 1.0
    return qs


def paired_draws(method, rng, draws, a, c, b, k):
    m, n = a+c, b+c
    # Unified neighbor positions are [old-only | common | new-only].
    if method == "independent":
        return ordered_sample(rng, draws, m, k), a+ordered_sample(rng, draws, n, k)
    if method == "priority":
        # Explicit iid priorities on the entire union, shared for common vertices.
        old = np.empty((draws, k), int)
        new = np.empty_like(old)
        chunk = max(1, 1000000 // (a+b+c))
        for start in range(0, draws, chunk):
            stop = min(draws, start+chunk)
            keys = rng.random((stop-start, a+b+c))
            old[start:stop] = np.argpartition(keys[:, :m], k-1, axis=1)[:, :k]
            new[start:stop] = a+np.argpartition(keys[:, a:], k-1, axis=1)[:, :k]
        return old, new
    u = rng.random(draws)
    x = np.searchsorted(cdf(m, c, k), u, side="right")
    y = np.searchsorted(cdf(n, c, k), u, side="right")
    common = a+ordered_sample(rng, draws, c, k)
    cols = np.arange(k)[None, :]

    def assemble(counts, exclusive_size, offset):
        out = np.empty((draws, k), int)
        r, j = np.where(cols < counts[:, None])
        out[r, j] = common[r, j]
        r, j = np.where(cols >= counts[:, None])
        excl = ordered_sample(rng, draws, exclusive_size, k)
        out[r, j] = offset+excl[r, j-counts[r]]
        return out
    return assemble(x, a, 0), assemble(y, b, a+c)


def count_intervals(n, c, k):
    prev = Fraction(0)
    intervals = {}
    for x in range(max(0,k-n+c), min(c,k)+1):
        upper = prev + Fraction(math.comb(c,x)*math.comb(n-c,k-x), math.comb(n,k))
        intervals[x] = (prev, upper)
        prev = upper
    assert prev == 1
    return intervals


def self_test():
    """Enumerate labeled sample-pair law and priority permutations, independently."""
    cases = strict = 0
    for total in range(1,7):
        for a in range(total+1):
            for b in range(total-a+1):
                c = total-a-b
                m, n = a+c, b+c
                for k in range(1, min(m,n)+1):
                    C = set(range(a, a+c))
                    lhs = [set(z) for z in itertools.combinations(range(m),k)]
                    rhs = [set(z) for z in itertools.combinations(range(a,total),k)]
                    marg_l, marg_r = [Fraction(0) for _ in lhs], [Fraction(0) for _ in rhs]
                    ix, iy = count_intervals(m,c,k), count_intervals(n,c,k)
                    joint_mean = joint_identical = Fraction(0)
                    for i,l in enumerate(lhs):
                        for j,r in enumerate(rhs):
                            x, y = len(l&C), len(r&C)
                            lo, hi = sorted((x,y))
                            if len(l&r) != lo:
                                continue
                            u = max(Fraction(0),min(ix[x][1],iy[y][1])-max(ix[x][0],iy[y][0]))
                            ways = math.comb(c,hi)*math.comb(hi,lo)*math.comb(a,k-x)*math.comb(b,k-y)
                            p = u/ways
                            marg_l[i] += p
                            marg_r[j] += p
                            joint_mean += p*lo
                            if l == r:
                                joint_identical += p
                    assert all(p == Fraction(1,len(lhs)) for p in marg_l)
                    assert all(p == Fraction(1,len(rhs)) for p in marg_r)
                    bound = Fraction(k*c,max(m,n))
                    assert joint_mean == bound
                    assert joint_identical == Fraction(math.comb(c,k),math.comb(max(m,n),k))
                    priority_sum = priority_identical = 0
                    for order in itertools.permutations(range(total)):
                        l = {v for v in [z for z in order if z < m][:k]}
                        r = {v for v in [z for z in order if z >= a][:k]}
                        priority_sum += len(l&r)
                        priority_identical += int(l==r)
                    priority_mean = Fraction(priority_sum,math.factorial(total))
                    assert Fraction(priority_identical,math.factorial(total)) == Fraction(math.comb(c,k),math.comb(total,k))
                    assert abs(float(priority_mean)-bottom_expected(a,c,b,k)) < 1e-12
                    assert priority_mean <= bound
                    assert (priority_mean < bound) == (min(a,b,c) > 0 and min(m,n) > k)
                    strict += int(priority_mean < bound)
                    cases += 1
    # Verify the numeric implementation samples valid sets in boundary regimes.
    rng = np.random.default_rng(154)
    for a,c,b in [(0,4,0),(3,0,4),(2,2,0),(1,2,5),(4,3,3)]:
        for method in METHODS:
            for k in range(1,min(a+c,b+c)+1):
                l,r = paired_draws(method,rng,256,a,c,b,k)
                assert np.all((0<=l)&(l<a+c)) and np.all((a<=r)&(r<a+c+b))
                assert np.all(np.diff(np.sort(l),axis=1)>0) and np.all(np.diff(np.sort(r),axis=1)>0)
    return {"labeled_small_cases":cases,"strict_priority_gaps":strict,"max_union_size":6,
            "checks":"exact rational sample marginals and overlap attainment; permutation enumeration vs priority DP"}


def signed_feature(seed, filename, v):
    return 1 if stable_seed(seed, filename, "feature", v) % 2 else -1


def measure(anchor, A, B, degree, signs, seed, draws, k):
    common = A & B
    universe = sorted(A-common) + sorted(common) + sorted(B-common)
    a, c, b = len(A)-len(common), len(common), len(B)-len(common)
    features = np.asarray([(degree[v],signs[v]) for v in universe])
    true_diff = features[a:].mean(axis=0)-features[:a+c].mean(axis=0)
    optimal = k*c / max(a+c,b+c)
    priority = bottom_expected(a,c,b,k)
    shareable = math.comb(c,k)
    row = dict(anchor=anchor,old_size=a+c,new_size=b+c,common_size=c,
               expected_independent=k*k*c/((a+c)*(b+c)),expected_priority=priority,
               expected_count=optimal,exact_gain=optimal-priority,
               priority_ties_bound=int(min(a,b,c) == 0 or min(a+c,b+c) == k),
               exact_independent_batch=shareable/(math.comb(a+c,k)*math.comb(b+c,k)),
               exact_priority_batch=shareable/math.comb(a+b+c,k),
               exact_count_batch=shareable/math.comb(max(a+c,b+c),k),
               target_degree_delta=true_diff[0],target_sign_delta=true_diff[1])
    for method in METHODS:
        rng = np.random.default_rng(stable_seed(seed,anchor,k,method))
        start = perf_counter()
        l,r = paired_draws(method,rng,draws,a,c,b,k)
        duration = perf_counter()-start
        overlap = (l[:,:,None] == r[:,None,:]).sum(axis=(1,2))
        diffs = (features[r].mean(axis=1)-features[l].mean(axis=1))
        row.update({method+"_overlap":overlap.mean(),method+"_identical_batch":(overlap==k).mean(),
                    method+"_us_per_draw":duration*1e6/draws})
        for j,label in enumerate(("degree","sign")):
            row[method+"_"+label+"_variance"] = diffs[:,j].var(ddof=1)
            row[method+"_"+label+"_bias_mc"] = diffs[:,j].mean()-true_diff[j]
    return row


def run(cfg):
    started = perf_counter()
    tests = self_test()
    if cfg.self_test:
        print(json.dumps(tests))
        return
    cfg.out_dir.mkdir(parents=True,exist_ok=True)
    files = {p.name.lower():p for p in cfg.data_dir.glob("*.gz")}
    chosen = [files[n.lower()] for n in cfg.datasets if n.lower() in files]
    if not chosen:
        raise ValueError("No recognized .txt.gz input files in --data-dir")
    if min(cfg.fanouts)<1 or cfg.max_nodes<1 or cfg.draws<2:
        raise ValueError("Require positive fanouts/max-nodes and at least two draws")
    metadata = dict(seed=cfg.seed, draws=cfg.draws, max_nodes_per_stratum=cfg.max_nodes,
                    fanouts=cfg.fanouts, numpy=np.__version__, scipy=scipy_version,
                    python=sys.version, platform=platform.platform(), tests=tests, datasets={},
                    missing_datasets=[n for n in cfg.datasets if n.lower() not in files],
                    selection="All eligible anchors, capped uniformly without replacement within dataset/variant/fanout/stratum.",
                    timing="Batched wall time per draw, including cached CDF first use; explicit buffer implementation; excludes graph loading, partition preparation, feature aggregation.",
                    bootstrap="Resample selected anchors within each nonempty regime; 500 replicates; mean of paired node-level values; descriptive, ignores graph dependence.")
    with (cfg.out_dir/"nodes.csv").open("w",newline="",encoding="utf-8") as nf, (cfg.out_dir/"regimes.csv").open("w",newline="",encoding="utf-8") as sf:
        nw = sw = None
        for path in chosen:
            print(f"Loading {path.name}",flush=True)
            snapshots, info = load_snapshots(path, cfg.seed)
            with path.open("rb") as f:
                info["sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
            metadata["datasets"][path.name] = info
            first = snapshots[0][1]
            vertex_ids = {v for _,old,new in snapshots for g in (old,new) for vs in g.values() for v in vs}
            degrees = {v:math.log1p(len(first.get(v,()))) for v in vertex_ids}
            signs = {v:signed_feature(cfg.seed,path.name,v) for v in vertex_ids}
            for variant,old,new in snapshots:
                for k in cfg.fanouts:
                    groups = defaultdict(list)
                    for u in sorted(old.keys() & new.keys()):
                        A,B = old[u],new[u]
                        if min(len(A),len(B)) < k:
                            continue
                        c = len(A&B)
                        groups[stratum(len(A)-c,c,len(B)-c)].append(u)
                    for label in STRATA:
                        population = groups[label]
                        sd = stable_seed(cfg.seed,path.name,variant,k,label)
                        rng = np.random.default_rng(sd)
                        anchors = sorted(rng.choice(population,min(cfg.max_nodes,len(population)),replace=False).tolist())
                        base = dict(dataset=path.name,variant=variant,fanout=k,stratum=label)
                        rows = []
                        for u in anchors:
                            row = {**base, **measure(u,old[u],new[u],degrees,signs,sd,cfg.draws,k)}
                            if nw is None:
                                nw = csv.DictWriter(nf,fieldnames=list(row))
                                nw.writeheader()
                            nw.writerow(row)
                            rows.append(row)
                        s = dict(**base,eligible=len(population),sampled=len(rows))
                        metrics = {"exact_gain": [r["exact_gain"] for r in rows],
                                   "priority_ties_fraction": [r["priority_ties_bound"] for r in rows]}
                        for f in ("degree","sign"):
                            metrics[f+"_variance_priority_minus_count"] = [r["priority_"+f+"_variance"]-r["count_"+f+"_variance"] for r in rows]
                        for method in METHODS:
                            metrics["exact_"+method+"_batch"] = [r["exact_"+method+"_batch"] for r in rows]
                            for key in ("overlap","identical_batch","us_per_draw","degree_variance","sign_variance"):
                                metrics[method+"_"+key] = [r[method+"_"+key] for r in rows]
                        boot = rng.integers(len(rows),size=(500,len(rows))) if rows else None
                        for key,vs in metrics.items():
                            s[key] = float(np.mean(vs)) if rows else ""
                            if key == "exact_gain" or key.endswith("minus_count"):
                                ci = np.quantile(np.asarray(vs)[boot].mean(axis=1),[.025,.975]) if rows else ("","")
                                s[key+"_lo"], s[key+"_hi"] = ci
                        if sw is None:
                            sw = csv.DictWriter(sf,fieldnames=list(s))
                            sw.writeheader()
                        sw.writerow(s)
                    nf.flush()
                    sf.flush()
    metadata["elapsed_seconds"] = perf_counter()-started
    (cfg.out_dir/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Finished in {metadata['elapsed_seconds']:.1f}s",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--out-dir",type=Path,default=Path("results"))
    p.add_argument("--draws",type=int,default=256)
    p.add_argument("--max-nodes",type=int,default=150,help="Cap per dataset, variant, fanout and stratum")
    p.add_argument("--fanouts",type=int,nargs="+",default=[2,4,8])
    p.add_argument("--datasets",nargs="+",default=DEFAULT_FILES)
    p.add_argument("--seed",type=int,default=20261123)
    p.add_argument("--self-test",action="store_true")
    run(p.parse_args())
