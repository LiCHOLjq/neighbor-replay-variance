"""Compare count coordination and minimum variance at the same replay ceiling.

Run from the artifact directory:
python -B revision/count_comparison.py --data-dir inputs --out-dir revision/count_results

Both policies use the same changed, replayable vertices, fanout two, and frozen
capped old outdegree. All calculations through aggregation use exact fractions.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb, lcm
from pathlib import Path
from statistics import mean, median

ARTIFACT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT))
from experiment import count_intervals, load_snapshots
from histograms import endpoints
from revision.change_decision import FANOUT as K, FILES, MAX_BATCHES, SEED


def subset_moments(group, feature):
    """Mean of one item and variance of a uniform subset sum of each feasible size."""
    n = len(group)
    if not n:
        return Fraction(0), [Fraction(0)]
    total = sum(feature[v] for v in group)
    squares = sum(feature[v] ** 2 for v in group)
    population_var = Fraction(n * squares - total**2, n**2)
    variances = [s * (n - s) * population_var / max(n - 1, 1)
                 for s in range(min(n, K) + 1)]
    return Fraction(total, n), variances


def count_policy(old, new, feature):
    """Integrate over the shared uniform variate used to choose the two counts."""
    common = old & new
    left, vl = subset_moments(old - new, feature)
    right, vr = subset_moments(new - old, feature)
    shared, vc = subset_moments(common, feature)
    old_cdf = count_intervals(len(old), len(common), K)
    new_cdf = count_intervals(len(new), len(common), K)
    mass = replay = first = second = Fraction(0)
    for i, (a, b) in old_cdf.items():
        for j, (c, d) in new_cdf.items():
            w = min(b, d) - max(a, c)
            if w <= 0:
                continue
            # The shorter common prefix cancels. The remaining |j-i| common
            # items form a uniform subset, independent of both exclusive draws.
            mu = (K - j) * right - (K - i) * left + (j - i) * shared
            var = vr[K - j] + vl[K - i] + vc[abs(j - i)]
            mass += w
            first += w * mu
            second += w * (mu**2 + var)
            if i == j == K:
                replay += w
    delta = (Fraction(sum(feature[v] for v in new), len(new))
             - Fraction(sum(feature[v] for v in old), len(old)))
    if mass != 1 or first != K * delta:
        raise ArithmeticError("Invalid count mass or mean")
    return replay, (second - first**2) / K**2


def covariance_check(old, new, feature, cap, count_var):
    """Independently use two marginal variances and a covariance at fanout two."""
    def moments(group):
        if not group:
            return Fraction(0), Fraction(0)
        mu = Fraction(sum(feature[v] for v in group), len(group))
        return mu, Fraction(sum(feature[v]**2 for v in group), len(group)) - mu**2

    c, m, n = len(old & new), len(old), len(new)
    mu, vc = moments(old & new)
    ml, _ = moments(old - new)
    mr, _ = moments(new - old)
    _, vl = moments(old)
    _, vr = moments(new)

    def tails(size):
        # P(count >= 1) and P(count >= 2) have closed forms at fanout two.
        total = comb(size, 2)
        return 1 - Fraction(comb(size - c, 2), total), Fraction(comb(c, 2), total)

    # A joint upper-tail probability is the smaller of its two marginal tails.
    left, right = tails(m), tails(n)
    product = sum(min(x, y) for x in left for y in right)  # E[ij]
    shorter = sum(min(x, y) for x, y in zip(left, right))  # E[min(i,j)]
    # For fixed counts, the nested prefix sums have covariance
    # vc * (c * min(i,j) - ij) / (c-1). Add the covariance of conditional means.
    cov = vc * (c * shorter - product) / (c - 1)
    cov += (mu - ml) * (mu - mr) * (product - sum(left) * sum(right))
    var = (2 * (m - 2) * vl / (m - 1) + 2 * (n - 2) * vr / (n - 1) - 2 * cov) / 4
    if min(left[1], right[1]) != cap or var != count_var:
        raise ArithmeticError("Count covariance check failed")


def labeled_check(old, new, feature, cap, count_var, endpoint_var):
    """Check both policies by enumerating labeled batches on bounded supports."""
    common = old & new

    def batches(group):
        return [(s, len(s & common), sum(feature[v] for v in s))
                for s in map(frozenset, combinations(sorted(group), K))]

    left, right = batches(old), batches(new)
    m, n = len(left), len(right)
    den = lcm(m, n)
    delta = mean(Fraction(y) for _, _, y in right) - mean(Fraction(x) for _, _, x in left)

    # Couple sorted empirical counts on a uniform grid, independently of the
    # hypergeometric CDF. Conditional on counts, each nested pair is equiprobable.
    def ranks(side):
        return sorted(i for _, i, _ in side for _ in range(den // len(side)))

    joint = Counter(zip(ranks(left), ranks(right)))
    pairs = [(s, t, i, j, y - x) for s, i, x in left for t, j, y in right
             if len(s & t) == min(i, j)]
    ways = Counter((i, j) for _, _, i, j, _ in pairs)
    rows, cols = Counter(), Counter()
    replay = variance = Fraction(0)
    for s, t, i, j, diff in pairs:
        p = Fraction(joint[i, j], den * ways[i, j])
        rows[s] += p
        cols[t] += p
        replay += p * (s == t)
        variance += p * ((diff - delta) / K)**2
    if (any(rows[s] != Fraction(1, m) for s, _, _ in left)
            or any(cols[t] != Fraction(1, n) for t, _, _ in right)
            or (replay, variance) != (cap, count_var)):
        raise ArithmeticError("Labeled count comparison failed")

    # Reserve the largest possible mass for each shared batch ID. Explicitly
    # sort the remaining copies of individual batches, without score histograms.
    reserve = den // max(m, n)

    def residual(side):
        return sorted(x for s, _, x in side
                      for _ in range(den // len(side) - reserve * (s <= common)))

    a, b = residual(left), residual(right)
    kept = den - len(a)
    cost = kept * delta**2 + sum((y - x - delta)**2 for x, y in zip(a, b, strict=True))
    if Fraction(kept, den) != cap or cost / (den * K**2) != endpoint_var:
        raise ArithmeticError("Labeled endpoint comparison failed")


def read_csv(name):
    with (ARTIFACT / name).open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference_rows():
    refs = {}
    for r in read_csv("results/hist/endpoints.csv"):
        if (r["encoding"] == "cap31" and int(r["k"]) == K
                and r["stratum"] != "identical" and int(r["common_batches"]) > 0):
            key = r["dataset"], int(r["node"])
            if key in refs:
                raise ValueError(f"Repeated endpoint reference for {key}")
            refs[key] = r
    return refs


def email_audit(dataset, before, after):
    """Distinguish the separate mixed-stratum sampler benchmark from this census."""
    mixed, replayable = set(), set()
    for u in before.keys() & after.keys():
        old, new = before[u], after[u]
        if min(len(old), len(new)) >= K and old & new and old - new and new - old:
            mixed.add(u)
        if old != new and len(old & new) >= K:
            replayable.add(u)
    sample = {int(r["anchor"]) for r in read_csv("results/samplers/nodes.csv")
              if r["dataset"] == dataset and r["variant"] == "temporal_halves"
              and r["stratum"] == "mixed" and int(r["fanout"]) == K}
    if not sample or not sample <= mixed:
        raise ValueError("Inconsistent mixed-stratum sampler reference")
    return dict(mixed=len(mixed), replayable=len(replayable), intersection=len(mixed & replayable),
                mixed_sample=len(sample), sample_replayable=len(sample & replayable),
                sample_one_common_neighbor=sum(len(before[u] & after[u]) == 1 for u in sample))


def compare(dataset, anchor, old, new, feature, ref):
    # Enumerate single-side batch scores directly for this fanout. The archived
    # histogram sweep used a generating function instead.
    hist = [Counter(sum(feature[v] for v in batch) for batch in combinations(group, K))
            for group in (old, new, old & new)]
    end = endpoints(*hist, K)
    for field in ("support_old", "support_new", "common_batches", "max_copy_num",
                  "mass_den", "endpoint_var_num", "var_den"):
        if end[field] != int(ref[field]):
            raise ArithmeticError(f"Endpoint mismatch for {dataset}, {anchor}, {field}")
    cap = Fraction(comb(len(old & new), K), comb(max(len(old), len(new)), K))
    replay, count_var = count_policy(old, new, feature)
    endpoint_var = Fraction(end["endpoint_var_num"], end["var_den"])
    if not (replay == cap == Fraction(end["max_copy_num"], end["mass_den"])
            and 0 <= endpoint_var <= count_var):
        raise ArithmeticError(f"Replay or variance mismatch for {dataset}, {anchor}")
    covariance_check(old, new, feature, cap, count_var)
    bounded = max(end["support_old"], end["support_new"]) <= MAX_BATCHES
    if bounded:
        labeled_check(old, new, feature, cap, count_var, endpoint_var)
    return dict(dataset=dataset, anchor=anchor, old_degree=len(old), new_degree=len(new),
                common=len(old & new), bounded=int(bounded), pmax_num=cap.numerator,
                pmax_den=cap.denominator, count_var_num=count_var.numerator,
                count_var_den=count_var.denominator, endpoint_var_num=endpoint_var.numerator,
                endpoint_var_den=endpoint_var.denominator, strict_improvement=int(endpoint_var < count_var),
                reduction_pct=float(100 * (1 - endpoint_var / count_var)) if count_var else "")


def summarize(dataset, rows):
    selected = [r for r in rows if dataset == "pooled" or r["dataset"] == dataset]
    counts = [Fraction(r["count_var_num"], r["count_var_den"]) for r in selected]
    ends = [Fraction(r["endpoint_var_num"], r["endpoint_var_den"]) for r in selected]
    reductions = [100 * (1 - e / c) for c, e in zip(counts, ends) if c > 0]
    return dict(dataset=dataset, anchors=len(selected), labeled_checks=sum(r["bounded"] for r in selected),
                strict_improvements=sum(r["strict_improvement"] for r in selected),
                mean_count_variance=float(mean(counts)), mean_endpoint_variance=float(mean(ends)),
                positive_count_variance=len(reductions), zero_count_variance=len(selected) - len(reductions),
                median_reduction_pct=float(median(reductions)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ARTIFACT / "inputs")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT / "revision/count_results")
    args = parser.parse_args()
    if K != 2:
        raise ValueError("This comparison requires fanout two")
    refs = reference_rows()
    truth = {(r["dataset"], int(r["anchor"])): r["truth"]
             for r in read_csv("revision/endpoint_results/per_anchor.csv")
             if r["policy"] == "maximum" and int(r["pmax_num"]) > 0}
    if set(refs) != set(truth):
        raise ValueError("Capped-degree and log-bin reference cohorts differ")
    rows, hashes = [], {}
    for dataset in FILES:
        path = args.data_dir / dataset
        hashes[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshots, _ = load_snapshots(path, SEED)
        _, before, after = next(s for s in snapshots if s[0] == "temporal_halves")
        if dataset == "email-Eu-core-temporal.txt.gz":
            email = email_audit(dataset, before, after)
        feature = {v: min(len(before.get(v, ())), 31)
                   for graph in (before, after) for neighbors in graph.values() for v in neighbors}
        for u in sorted(before.keys() & after.keys()):
            old, new = before[u], after[u]
            if old != new and len(old & new) >= K:
                rows.append(compare(dataset, u, old, new, feature, refs.pop((dataset, u))))
    if refs:
        raise ValueError("Incomplete endpoint coverage")
    summaries = [summarize(ds, rows) for ds in (*FILES, "pooled")]
    zero_variance = {(r["dataset"], r["anchor"]) for r in rows if not r["count_var_num"]}
    zero_truth = {key for key, value in truth.items() if value == "neutral"}
    meta = dict(
        fanout=K, variant="temporal_halves", feature="min(31, old outdegree), frozen",
        population="All changed vertices with at least k common neighbors.",
        replay="Both policies attain the same per-vertex pmax. Fractions are in lowest terms.",
        variance="Variance of the new sample mean minus the old sample mean.",
        aggregation="Equal weight per vertex. Both means include zeros. Median of 100*(1-endpoint/count) over positive count variances only. Blank reductions denote zero denominators.",
        checks=dict(archived_integer_endpoints=len(rows), matched_log_bin_vertices=len(truth),
                    covariance_checks=len(rows),
                    covariance_method="Marginal variances and nested-prefix covariance using joint count tails.",
                    labeled_batch_pairs_checked_at_vertices=summaries[-1]["labeled_checks"],
                    max_batches_per_side_for_labeled_check=MAX_BATCHES,
                    labeled_method="Uniform marginal and replay checks plus exact variance from nested batch pairs. Endpoint checked by sorting residual copies of labeled batches."),
        exclusions=dict(zero_count_variance=len(zero_variance), zero_log_bin_mean_change=len(zero_truth),
                        intersection=len(zero_truth & zero_variance)),
        email_sampler_populations=email, source_sha256=hashes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "per_anchor.csv", rows)
    write_csv(args.out_dir / "summary.csv", summaries)
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n",
                                                encoding="utf-8", newline="\n")
    print(json.dumps(summaries[-1]))


if __name__ == "__main__":
    main()
