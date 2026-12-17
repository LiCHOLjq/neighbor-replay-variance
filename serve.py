"""Single-threaded CPU microbenchmark of local reuse across two frozen snapshots.

Run python serve.py --plans plans.json --out service.json. Each input record has
dataset, node, A, B, one, two and joint. A and B contain [ID, score] pairs.
Each precomputed transport table contains [left trajectory, right trajectory,
probability] triples. A trajectory is a list of [common flag, score] pairs.
Only one has length 1. Both two and joint have length 2.

The four requests per draw are A1, B1, A2 and B2. The separate policy draws
twice and need not give nested samples. All other policies draw once and
truncate. All methods share the same one-hop nonlinear operator, caching rule
and local feature store. This is a CPU prototype, without multilayer traversal,
training, cross-draw caching or a network stack. LP construction is upstream.
"""

import argparse
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import random
import tracemalloc
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

from twolayer import require_original_ids

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy.stats import t


METHODS = ("independent", "priority", "separate", "joint")
REQUESTS = (("A", 1), ("B", 1), ("A", 2), ("B", 2))


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big")


def check_plan(entries, k, counts):
    """Validate both ordered class laws and compute exact unordered hit rates."""
    laws = [Counter(), Counter()]
    hits = [0.0] * k
    for left, right, p in entries:
        if not math.isfinite(p) or p <= 0:
            raise ValueError("Expected positive finite plan weights")
        for law, path in zip(laws, (left, right)):
            if len(path) != k or any(flag not in (0, 1) for flag, score in path):
                raise ValueError("Invalid trajectory length or flag")
            law[tuple(map(tuple, path))] += p
        for i in range(1, k + 1):
            if all(flag for flag, _ in left[:i]) and sorted(left[:i]) == sorted(right[:i]):
                hits[i - 1] += p
    tv = 0.0
    for observed, sizes in zip(laws, counts):
        n = sum(sizes.values())
        mass = math.fsum(observed.values())
        if abs(mass - 1) > 1e-7:
            raise ValueError(f"Plan mass {mass} differs from one")
        # Each class path lifts uniformly to all its feasible ordered ID paths.
        # The missing native mass can be recovered without enumerating paths.
        overlap = 0.0
        for path, p in observed.items():
            ideal = sizes[path[0]] / n
            if k == 2:
                ideal *= (sizes[path[1]] - (path[0] == path[1])) / (n - 1)
            if ideal <= 0:
                raise ValueError(f"Impossible path {path}")
            overlap += min(p / mass, ideal)
        tv = max(tv, 1.0 - overlap)
    if tv > 1e-7:
        raise ValueError(f"Ordered class law has total variation {tv}")
    return [min(1., x / mass) for x in hits], tv


def audit_record(record):
    rows = [dict(record[s]) for s in ("A", "B")]
    for s, row in zip(("A", "B"), rows):
        if len(row) != len(record[s]) or len(row) < 2:
            raise ValueError(f"Snapshot {s} requires at least two distinct IDs and no duplicates")
    shared = rows[0].keys() & rows[1].keys()
    if any(rows[0][i] != rows[1][i] for i in shared):
        raise ValueError("A shared ID changed its frozen score")
    counts = [Counter((int(i in shared), score) for i, score in r.items()) for r in rows]
    one, e1 = check_plan(record["one"], 1, counts)
    two, e2 = check_plan(record["two"], 2, counts)
    joint, ej = check_plan(record["joint"], 2, counts)
    a, b = map(len, rows)
    c = len(shared)
    return {
        "independent": [math.comb(c, k) / (math.comb(a, k) * math.comb(b, k)) for k in (1, 2)],
        "priority": [math.comb(c, k) / math.comb(a + b - c, k) for k in (1, 2)],
        "separate": [one[0], two[1]], "joint": joint,
    }, max(e1, e2, ej)


def make_table(entries, pools):
    """Index the supplied sparse plan and precompute conditional ID positions."""
    cdf, specs = [], []
    mass = 0.0
    for left, right, p in entries:
        # A bucket is shared across snapshots only for common IDs. Repeated
        # occurrences on each side read successive positions of one permutation.
        sizes, slots = {}, []
        for side, path in enumerate((left, right)):
            used = Counter()
            indices = []
            for common, score in path:
                key = (2 if common else side, score)
                rank = used[key]
                used[key] += 1
                sizes[key] = max(sizes.get(key, 0), rank + 1)
                indices.append((key, rank))
            slots.append(tuple(indices))
        # Flatten the sampled bucket prefixes in bucket order.
        order = [(key, j) for key, size in sizes.items() for j in range(size)]
        ids = [tuple(order.index(i) for i in seq) for seq in slots]
        specs.append((tuple((pools[key], size) for key, size in sizes.items()), *ids))
        mass += p
        cdf.append(mass)

    def draw(rng):
        groups, ia, ib = specs[bisect_right(cdf, rng.random() * mass)]
        values = []
        for pool, size in groups:
            if size == 1:
                values.append(rng.choice(pool))
            else:
                values.extend(rng.sample(pool, 2))
        if len(ia) == 1:
            return (values[ia[0]],), (values[ib[0]],)
        return (values[ia[0]], values[ia[1]]), (values[ib[0]], values[ib[1]])

    return draw


def sampler(record, method):
    a, b = (tuple(i for i, _ in record[s]) for s in ("A", "B"))
    if method == "independent":
        def pair(rng):
            return tuple(rng.sample(a, 2)), tuple(rng.sample(b, 2))
    elif method == "priority":
        aset, bset = set(a), set(b)
        union = tuple(sorted(aset | bset))

        def pair(rng):
            # A uniform union permutation implements common random priorities
            # without finite-key ties. Restrict its order to each snapshot.
            order = list(union)
            rng.shuffle(order)
            left, right = [], []
            for i in order:
                if len(left) < 2 and i in aset:
                    left.append(i)
                if len(right) < 2 and i in bset:
                    right.append(i)
                if len(left) == len(right) == 2:
                    break
            return tuple(left), tuple(right)
    elif method in ("separate", "joint"):
        common = set(a) & set(b)
        pools = defaultdict(list)
        for side, s in enumerate(("A", "B")):
            for i, score in record[s]:
                if i not in common:
                    pools[side, score].append(i)
                elif side == 0:
                    pools[2, score].append(i)
        if method == "separate":
            single = make_table(record["one"], pools)
            double = make_table(record["two"], pools)
            return lambda rng: single(rng) + double(rng)
        pair = make_table(record["joint"], pools)
    else:
        raise ValueError(method)

    def nested(rng):
        left, right = pair(rng)
        return left[:1], right[:1], left, right

    return nested


class Operator:
    """Frozen Gaussian features, self-plus-mean projection, tanh and scalar readout."""

    def __init__(self, records, seed, width):
        require_original_ids(records)
        rng = np.random.default_rng(seed_for(seed, "weights"))
        self.ws, self.wn = rng.standard_normal((2, width, width)) / math.sqrt(width)
        self.readout = rng.standard_normal(width) / math.sqrt(width)
        self.version = (seed, width)
        self.features = defaultdict(dict)
        for record in records:
            dataset = record["dataset"]
            vertices = {record["node"]} | {i for s in ("A", "B") for i, _ in record[s]}
            for i in vertices:
                if i not in self.features[dataset]:
                    gen = np.random.default_rng(seed_for(seed, "feature", dataset, i))
                    self.features[dataset][i] = gen.standard_normal(width)

    def evaluate(self, dataset, node, ids):
        x = self.features[dataset]
        mean = x[ids[0]] if len(ids) == 1 else (x[ids[0]] + x[ids[1]]) * 0.5
        state = np.tanh(self.ws @ x[node] + self.wn @ mean)
        return state, float(self.readout @ state)

    def serve(self, dataset, node, samples):
        cache, outputs, hits = {}, [], []
        for sample in samples:
            ids = tuple(sorted(sample))
            key = (dataset, node, self.version, len(ids), ids)
            hits.append(key in cache)
            if not hits[-1]:
                cache[key] = self.evaluate(dataset, node, ids)
            outputs.append(cache[key])
        return outputs, hits[1], hits[3]

    def reference(self, record, side, k):
        # An exhaustive uniform single-request reference, outside timed calls.
        ids = sorted(i for i, _ in record[side])
        values = np.fromiter((self.evaluate(record["dataset"], record["node"], subset)[1]
                              for subset in itertools.combinations(ids, k)), dtype=float)
        return len(values), float(values.mean()), float(values.std())


def memory_profile(records, op, method, seed):
    """Repeat separately to keep allocation tracing out of every timed path."""
    rng = random.Random(seed_for(seed, "memory", method))
    gc.collect()
    tracemalloc.start()
    try:
        draws = [sampler(row, method) for row in records]
        resident, setup_peak = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        for row, draw in zip(records, draws):
            for _ in range(32):
                op.serve(row["dataset"], row["node"], draw(rng))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {"index_traced_bytes": resident, "init_peak_traced_bytes": setup_peak,
            "peak_traced_bytes": peak - resident, "index_plus_online_peak_traced_bytes": peak}


def check_cache(records, op, methods, seed):
    checks = 0
    for method, draws in methods.items():
        rng = random.Random(seed_for(seed, "warmup", method))
        for record, draw in zip(records, draws):
            key = (record["dataset"], record["node"])
            for _ in range(16):
                samples = draw(rng)
                results, h1, h2 = op.serve(*key, samples)
                if h1 != (samples[0] == samples[1]) or h2 != (set(samples[2]) == set(samples[3])):
                    raise AssertionError("Incorrect cache hit")
                for (side, k), ids, (state, score) in zip(REQUESTS, samples, results):
                    if len(set(ids)) != k or not set(ids) <= dict(record[side]).keys():
                        raise AssertionError("Invalid sample")
                    exact, y = op.evaluate(*key, ids)
                    if not np.array_equal(exact, state) or y != score:
                        raise AssertionError("Cache changed an output")
                    checks += 1
    return checks


def run_block(records, op, draws, order, repeats, rng, histograms, sums):
    sample_ns = forward_ns = hit1 = hit2 = nested = prefixes = 0
    output_sum = 0.0
    for j in order:
        row, draw = records[j], draws[j]
        dataset, node = row["dataset"], row["node"]
        counts, totals = histograms[j], sums[j]
        for _ in range(repeats):
            start = perf_counter_ns()
            samples = draw(rng)
            mid = perf_counter_ns()
            outputs, one, two = op.serve(dataset, node, samples)
            end = perf_counter_ns()
            # All logging, auditing and statistics are outside timed intervals.
            sample_ns += mid - start
            forward_ns += end - mid
            hit1 += one
            hit2 += two
            a, b, aa, bb = samples
            nested += a[0] in aa and b[0] in bb
            prefixes += a[0] == aa[0] and b[0] == bb[0]
            for q, (ids, (_, y)) in enumerate(zip(samples, outputs)):
                counts[q][tuple(sorted(ids))] += 1
                totals[q] += y
                output_sum += y
    n = len(records) * repeats
    return {"hit1": hit1 / n, "hit2": hit2 / n, "saved_fraction": (hit1 + hit2) / (4 * n),
            "nested_fraction": nested / n, "ordered_prefix_fraction": prefixes / n,
            "sample_us": sample_ns / (1000 * n), "forward_us": forward_ns / (1000 * n),
            "total_us": (sample_ns + forward_ns) / (1000 * n),
            "output_mean": output_sum / (4 * n)}


def request_stats(records, refs, method, n, histograms, sums):
    for j, record in enumerate(records):
        for q, (side, k) in enumerate(REQUESTS):
            support, mu, sd = refs[j][q]
            counts = histograms[j][q]
            p = 1 / support
            l1 = sum(abs(c / n - p) for c in counts.values()) + (support - len(counts)) * p
            y = sums[j][q] / n
            se = sd / math.sqrt(n)
            yield {"dataset": record["dataset"], "node": record["node"], "method": method,
                   "snapshot": side, "fanout": k, "support": support, "draws": n,
                   "marginal_mae": l1 / support, "marginal_mcse": math.sqrt(p * (1 - p) / n),
                   "marginal_tv": 0.5 * l1, "output_reference": mu, "output_mean": y,
                   "output_error": y - mu, "output_mae": abs(y - mu), "output_mcse": se,
                   "output_error_ci95": [y - mu - 1.96 * se, y - mu + 1.96 * se]}


def interval(values):
    values = np.asarray(values, dtype=float)
    radius = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values))
    return [float(values.mean() - radius), float(values.mean() + radius)]


def mean_key(rows, key):
    return math.fsum(r[key] for r in rows) / len(rows)


def experiment(records, args):
    if not records or len({(r["dataset"], r["node"]) for r in records}) != len(records):
        raise ValueError("Expected a nonempty list of distinct (dataset, node) records")
    expected, tv = zip(*(audit_record(r) for r in records))
    start = perf_counter_ns()
    op = Operator(records, args.seed, args.width)
    common_ms = (perf_counter_ns() - start) / 1e6
    refs = [[op.reference(r, *q) for q in REQUESTS] for r in records]
    target_mean = math.fsum(mu for row in refs for _, mu, _ in row) / (4 * len(records))
    methods, init_ms = {}, {}
    for method in METHODS:
        start = perf_counter_ns()
        methods[method] = [sampler(r, method) for r in records]
        init_ms[method] = (perf_counter_ns() - start) / 1e6
    checks = check_cache(records, op, methods, args.seed)
    hist = {m: [[Counter() for _ in REQUESTS] for _ in records] for m in METHODS}
    sums = {m: [[0.] * 4 for _ in records] for m in METHODS}
    blocks = {m: [] for m in METHODS}
    for b in range(args.blocks):
        schedule = random.Random(seed_for(args.seed, "schedule", b))
        order = schedule.sample(range(len(records)), len(records))
        for rank, m in enumerate(schedule.sample(METHODS, len(METHODS))):
            rng = random.Random(seed_for(args.seed, "timing", b, m))
            stats = run_block(records, op, methods[m], order, args.draws, rng, hist[m], sums[m])
            stats.update(block=b, rank=rank, output_error=stats["output_mean"] - target_mean)
            blocks[m].append(stats)
    n = args.blocks * args.draws
    summary, requests, paired = [], [], []
    for m in METHODS:
        detail = list(request_stats(records, refs, m, n, hist[m], sums[m]))
        requests.extend(detail)
        result = {"method": m, "init_ms": init_ms[m], **memory_profile(records, op, m, args.seed)}
        for key in ("hit1", "hit2", "saved_fraction", "nested_fraction", "ordered_prefix_fraction",
                    "sample_us", "forward_us", "total_us", "output_error"):
            result[key] = mean_key(blocks[m], key)
            ci_key = key[:-3] + "_ci95_us" if key.endswith("_us") else key + "_ci95"
            result[ci_key] = interval([r[key] for r in blocks[m]])
        for k in (1, 2):
            rates = [e[m][k - 1] for e in expected]
            result[f"expected_hit{k}"] = math.fsum(rates) / len(rates)
            result[f"hit{k}_mcse"] = math.sqrt(sum(p * (1-p) for p in rates) / n) / len(rates)
        for key in ("marginal_mae", "marginal_mcse", "marginal_tv", "output_mae", "output_mcse"):
            result[key] = mean_key(detail, key)
        summary.append(result)
        if m != "joint":
            comparison = {"contrast": "joint minus " + m}
            for key in ("hit1", "hit2", "saved_fraction", "sample_us", "forward_us", "total_us"):
                diff = [r[key] - s[key] for r, s in zip(blocks["joint"], blocks[m])]
                comparison[key] = math.fsum(diff) / len(diff)
                comparison[key + "_ci95"] = interval(diff)
            paired.append(comparison)
    return {
        "config": {"targets": len(records), "seed": args.seed, "width": args.width,
                   "blocks": args.blocks, "draws_per_block_per_target": args.draws,
                   "draws_per_target": n, "batch_draws_per_method": len(records) * n,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "numpy": np.__version__, "scipy": scipy.__version__, "blas_threads_requested": 1,
                   "feature_and_model_init_ms": common_ms, "max_plan_marginal_tv": max(tv),
                   "warmup_cache_checks": checks, "memory_draws_per_target": 32},
        "definitions": {
            "latency": "Microseconds per four-request draw. Forward includes keying and cache use.",
            "init_ms": "All target sampler indices. Excludes LP solve, file I/O, validation and model.",
            "peak_traced_bytes": "Peak incremental tracemalloc bytes during a separate online replay above the prepared index baseline. Excludes shared inputs. This is not RSS.",
            "hit1, hit2": "Probability B reuses A's whole unordered subset at each fanout.",
            "saved_fraction": "Skipped evaluations divided by all four requested evaluations.",
            "nested_fraction": "Both singleton sets contained in their snapshot's pair.",
            "ordered_prefix_fraction": "Both singletons equal their snapshot's first draw.",
            "marginal_mae": "Mean absolute error of unordered subset probabilities, averaging within request before averaging requests.",
            "marginal_mcse": "Mean exact binomial standard error per subset probability.",
            "output_mae": "Mean absolute error of scalar sample means against exhaustive singleton means.",
            "output_mcse": "Mean native scalar SD divided by sqrt(draws per target).",
            "intervals": "Summary and paired intervals use block t intervals on fixed targets. Request intervals use normal approximations with native SD. All intervals are pointwise. Timing intervals describe one session.",
        },
        "summary": summary, "paired": paired, "requests": requests, "blocks": blocks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--draws", type=int, default=256, help="Draws per target per block")
    parser.add_argument("--seed", type=int, default=241228)
    parser.add_argument("--width", type=int, default=64)
    args = parser.parse_args()
    if args.blocks < 2 or args.draws < 1 or args.width < 1:
        parser.error("Use at least two blocks, one draw per block and one coordinate")
    raw = args.plans.read_bytes()
    report = experiment(json.loads(raw), args)
    report["config"]["plans_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
