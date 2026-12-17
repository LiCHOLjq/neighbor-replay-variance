"""Exact two-layer audit on the incoming-row service panel.

Run python twolayer.py in the study directory. Only the standard library is
needed. Read inputs/*.gz and results/plans.json and write results/twolayer.json.
The plan is applied at vertex u only. All other orders are independent across
vertices and snapshots and shared within one snapshot and draw. We integrate
over their prefixes analytically. The two requests are fixed before sampling.
There is no Monte Carlo error and no model fitting.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import platform
import statistics
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path


BASE = Path(__file__).resolve().parent
INPUTS = {
    "CollegeMsg": ("CollegeMsg.txt.gz", "50ae2d98ed3bad9ddb18dbd495a89e5e10cfb8f7e86932827db29fc41b41f9fa"),
    "Email-Eu": ("email-Eu-core-temporal.txt.gz", "f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6"),
    "MathOverflow": ("sx-mathoverflow-a2q.txt.gz", "1e160dcd3e685f7467f4869451899bae0299016080ae994895a900b57812ca78"),
}
SCHEDULES = ((1, 2), (2, 1))


def require_original_ids(plans):
    """Local rank labels preserve counts but cannot seed features or index a graph."""
    if any(v < 0 for record in plans for side in "AB" for v, _ in record[side]):
        raise ValueError("This computation needs SNAP IDs. In a working copy, run "
                         "python -B restore_ids.py --data inputs first.")


def read_graph(path, expected_hash):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    with gzip.open(path, "rt") as stream:
        events = [tuple(map(int, line.split()[:3])) for line in stream
                  if line.strip() and not line.startswith(("#", "%"))]
    cutoff = statistics.median(t for i, j, t in events if i != j)
    graphs = ({}, {})
    for i, j, t in events:
        if i != j:
            graphs[int(t >= cutoff)].setdefault(j, set()).add(i)
    return graphs, cutoff


def select_roots(dataset, graphs, u):
    candidates = [{r for r, neighbors in graph.items() if u in neighbors} for graph in graphs]
    common = candidates[0] & candidates[1]

    def key(r):
        return hashlib.sha256(f"907|{dataset}|{u}|{r}".encode()).digest()

    a, b = [min(common or pool, key=key, default=None) for pool in candidates]
    group = "excluded" if None in (a, b) else ("same" if a == b else "different")
    return {"dataset": dataset, "u": u, "r_A": a, "r_B": b, "panel": group,
            "candidates_A": len(candidates[0]), "candidates_B": len(candidates[1]),
            "common_candidates": len(common)}


def lift(plan, graphs, score):
    """Expand a transport atom by exact probabilities of shared ID permutations."""
    u = plan["node"]
    a, b = [g[u] for g in graphs]
    common = a & b
    pools = defaultdict(list)
    for side, ids in enumerate((a, b)):
        if sorted(plan["AB"[side]]) != [[v, score(v)] for v in sorted(ids)]:
            raise ValueError(f"Plan features or snapshot rows disagree at {u}")
        for v in sorted(ids):
            if v not in common or side == 0:
                pools[2 if v in common else side, score(v)].append(v)

    # joint.py solves an integral transportation problem at this exact scale.
    den = math.lcm(math.perm(len(a), 2), math.perm(len(b), 2))
    atoms = Counter()
    for left, right, prob in plan["joint"]:
        units = round(prob * den)
        if units <= 0 or abs(units / den - prob) > 1e-13:
            raise ValueError("Cannot reconstruct an integral transport atom")
        required = Counter()
        slots = []
        for side, path in enumerate((left, right)):
            seen = Counter()
            for shared, value in path:
                key = (2 if shared else side, value)
                slots.append((key, seen[key]))
                seen[key] += 1
            required |= seen
        keys = list(required)
        n = math.prod(math.perm(len(pools[k]), required[k]) for k in keys)
        mass = Q(units, den * n)
        choices = [itertools.permutations(pools[k], required[k]) for k in keys]
        for orders in itertools.product(*choices):
            selected = dict(zip(keys, orders))
            ids = tuple(selected[k][i] for k, i in slots)
            atoms[ids[:2], ids[2:]] += mass

    marginals = (Counter(), Counter())
    hits = [Q(0), Q(0)]
    for (pa, pb), p in atoms.items():
        for side, path in enumerate((pa, pb)):
            marginals[side][path] += p
        for k in (1, 2):
            if set(pa[:k]) == set(pb[:k]):
                hits[k - 1] += p
    for law, ids in zip(marginals, (a, b)):
        target = Q(1, math.perm(len(ids), 2))
        if any(law[pair] != target for pair in itertools.permutations(ids, 2)):
            raise ArithmeticError("Nonuniform ordered ID marginal")
    for k in (1, 2):
        if hits[k - 1] != Q(math.comb(len(common), k), math.comb(max(len(a), len(b)), k)):
            raise ArithmeticError("Input plan misses the replay ceiling")
    return atoms, marginals, hits


def add_mass(dest, law, factor=1, scale=1, offset=0):
    for x, p in law.items():
        dest[scale * x + offset] += factor * p


def convolve(p, q):
    out = Counter()
    for x, px in p.items():
        add_mass(out, q, px, offset=x)
    return out


def native_hidden(graph, feature):
    """First layer PMF in half units. Empty incoming rows return zero."""
    @lru_cache(None)
    def hidden(v, fanout):
        ids = graph.get(v, ())
        m = min(fanout, len(ids))
        if m == 0:
            return {0: Q(1)}
        counts = Counter(feature(i) for i in ids)
        outcomes = Counter()
        if m == 1:
            for x, n in counts.items():
                outcomes[2 * max(0, x)] += n
        else:
            for x, nx in counts.items():
                for y, ny in counts.items():
                    outcomes[max(0, x + y)] += nx * (ny - (x == y))
        den = math.perm(len(ids), m)
        return {z: Q(n, den) for z, n in outcomes.items() if n}
    return hidden


def uniform_second(children, fanout):
    """Uniformly select one or two distinct children and average their states.

    Each child law is in half units. Output laws are in quarter units.
    For two children subtract the diagonal from the ordered product of sums.
    """
    n = len(children)
    total = Counter()
    for child in children:
        add_mass(total, child)
    out = Counter()
    if min(n, fanout) == 1:
        add_mass(out, total, Q(1, n), scale=2)
    elif n >= 2:
        pairs = convolve(total, total)
        for child in children:
            add_mass(pairs, convolve(child, child), -1)
        add_mass(out, pairs, Q(1, n * (n - 1)))
    else:
        out[0] = Q(1)
    return out


def conditional_outputs(graph, hidden, feature, u, r, schedule, role, merged, paths):
    """Integrate all orders except the coupled u prefix, for one root at a time."""
    h0, h1 = schedule
    promoted = h0 if merged else h1
    if role == "u":
        # When r -> u also exists, the reverse request can be exposed too.
        @lru_cache(None)
        def at_u(prefix):
            return uniform_second([hidden(v, promoted if v == r else h1) for v in prefix], h0)

        return {path: at_u(tuple(sorted(path[:h0]))) for path in paths}

    # At r, condition on whether the first hop includes u. Every other child
    # keeps its own depth-one budget in both executions.
    others = [hidden(v, h1) for v in sorted(graph[r] - {u})]
    d = len(others) + 1
    s = min(h0, d)
    q = Q(s, d)
    absent = uniform_second(others, s) if q < 1 else {}
    other = Counter()
    if s == 2:
        for law in others:
            add_mass(other, law, Q(1, len(others)))

    @lru_cache(None)
    def at_r(value):
        out = Counter()
        add_mass(out, absent, 1 - q)
        if s == 1:
            out[2 * value] += q
        else:
            add_mass(out, other, q, offset=value)
        return out

    def state(path):
        return max(0, sum(feature(i) for i in path[:promoted]) * (2 // promoted))

    return {path: at_r(state(path)) for path in paths}


def moments(law):
    if sum(law.values()) != 1 or min(law.values()) < 0:
        raise ArithmeticError("Invalid output probability law")
    mu = sum(z * p for z, p in law.items()) / 4
    return mu, sum(z * z * p for z, p in law.items()) / 16 - mu * mu


def tv(a, b):
    return sum(abs(a[z] - b[z]) for z in a.keys() | b.keys()) / 2


def audit_request(graph, hidden, feature, u, r, schedule, role, marginal):
    root, companion = (r, u) if role == "r" else (u, r)
    h0, h1 = schedule
    d = len(graph[root])
    dc = len(graph[companion])
    eligible = companion in graph[root] and min(dc, h0) != min(dc, h1)
    q = Q(min(d, h0), d) if eligible else Q(0)
    # Direct singleton integrates uniform neighbor draws without consulting the LP.
    native = uniform_second([hidden(v, h1) for v in sorted(graph[root])], h0)
    mu, var = moments(native)
    result = {"root": root, "degree": d, "exposure": float(q),
              "native_mean": float(mu), "native_variance": float(var)}
    conditional_means = {}
    for mode in ("separate", "merged"):
        laws = conditional_outputs(graph, hidden, feature, u, r, schedule, role,
                                   mode == "merged", marginal)
        law = Counter()
        for path, p in marginal.items():
            add_mass(law, laws[path], p)
        mean, variance = moments(law)
        distance = tv(native, law)
        if distance > q or (mode == "separate" and distance):
            raise ArithmeticError("Marginal consistency or exposure bound failed")
        result.update({mode + "_tv": float(distance), mode + "_changed": bool(distance),
                       mode + "_shift": float(mean - mu), mode + "_mean": float(mean),
                       mode + "_variance": float(variance)})
        conditional_means[mode] = {path: sum(z * p for z, p in cond.items()) / 4
                                   for path, cond in laws.items()}
    return result, (mu, var, conditional_means)


def paired_changes(atoms, sides):
    """At fixed u paths, all residual randomness is independent across snapshots."""
    (ma, va, ca), (mb, vb, cb) = sides
    covariance = sum(p * (ca["separate"][a] - ma) * (cb["separate"][b] - mb)
                     for (a, b), p in atoms.items())
    independent = va + vb
    paired = independent - 2 * covariance
    if paired < 0:
        raise ArithmeticError("Negative paired variance")
    return {"mean_change": float(mb - ma), "independent_variance": float(independent),
            "paired_variance": float(paired), "covariance": float(covariance),
            "variance_direction": int(paired > independent) - int(paired < independent)}


def summarize(requests, changes):
    groups = ("panel", "role", "fanouts")
    keys = sorted({tuple(row[k] for k in groups) for row in requests})
    for values in keys:
        def matches(row):
            return tuple(row[k] for k in groups) == values

        rows = list(filter(matches, requests))
        paired = list(filter(matches, changes))
        stats = dict(zip(groups, values))
        stats.update(requests=len(rows), exposed=sum(x["exposure"] > 0 for x in rows),
                     mean_exposure=statistics.fmean(x["exposure"] for x in rows),
                     separate_max_tv=max(x["separate_tv"] for x in rows),
                     merged_changed=sum(x["merged_changed"] for x in rows),
                     merged_mean_tv=statistics.fmean(x["merged_tv"] for x in rows),
                     merged_max_tv=max(x["merged_tv"] for x in rows),
                     merged_mae=statistics.fmean(abs(x["merged_shift"]) for x in rows),
                     merged_shift=statistics.fmean(x["merged_shift"] for x in rows))
        if paired:
            stats.update(pairs=len(paired),
                         independent_variance=statistics.fmean(x["independent_variance"] for x in paired),
                         paired_variance=statistics.fmean(x["paired_variance"] for x in paired),
                         improved=sum(x["variance_direction"] < 0 for x in paired),
                         worsened=sum(x["variance_direction"] > 0 for x in paired))
        yield stats


def experiment(directory, plans):
    require_original_ids(plans)
    if Counter(p["dataset"] for p in plans) != Counter({key: 16 for key in INPUTS}):
        raise ValueError("Expected the 48-target joint service panel")
    if len({(p["dataset"], p["node"]) for p in plans}) != len(plans):
        raise ValueError("Duplicate service target")
    panel, requests, changes, cutoffs = [], [], [], {}
    for dataset, (filename, checksum) in INPUTS.items():
        graphs, cutoffs[dataset] = read_graph(directory / filename, checksum)

        def score(v):
            return (len(graphs[0].get(v, ())) + 1).bit_length() - 1

        def feature(v):
            return score(v) - 3

        hidden = [native_hidden(g, feature) for g in graphs]
        for plan in plans:
            if plan["dataset"] != dataset:
                continue
            u = plan["node"]
            chosen = select_roots(dataset, graphs, u)
            panel.append(chosen)
            atoms, marginals, hits = lift(plan, graphs, score)
            chosen.update(labeled_atoms=len(atoms), hit1=float(hits[0]), hit2=float(hits[1]))
            if chosen["panel"] == "excluded":
                continue
            for schedule, role in itertools.product(SCHEDULES, ("r", "u")):
                metadata = {"dataset": dataset, "u": u, "panel": chosen["panel"],
                            "role": role, "fanouts": schedule}
                sides = []
                for i, side in enumerate("AB"):
                    result, conditional = audit_request(
                        graphs[i], hidden[i], feature, u, chosen["r_" + side],
                        schedule, role, marginals[i])
                    requests.append(dict(metadata, snapshot=side, **result))
                    sides.append(conditional)
                if chosen["panel"] == "same":
                    changes.append(dict(metadata, r=chosen["r_A"], **paired_changes(atoms, sides)))
    return {
        "config": {
            "python": platform.python_version(), "input_sha256": {g: v[1] for g, v in INPUTS.items()},
            "median_timestamp": cutoffs, "split": "Incoming unique non-loop rows. A before median, B at or after.",
            "roots": "Minimize SHA256(907|dataset|u|r) over common downstream roots, falling back to each side separately. Exclude if either is missing.",
            "features": "Frozen floor(log2(1 + in-degree in A)) minus 3.",
            "model": "ReLU of sampled incoming mean, then sampled incoming mean. No self term. Empty mean zero.",
            "coupling": "Lift joint plan at u with common ID orders per score. Independent uniform orders elsewhere, shared within a snapshot and draw.",
            "audit": "Exact rational probabilities through all per-request comparisons. JSON statistics are rounded to binary64. Native means the mathematical singleton law.",
            "summary": "Equal weight per (dataset,u,snapshot) within each panel, role and schedule. TV compares complete scalar output laws. Shift is merged minus singleton. MAE averages absolute shifts.",
            "changes": "Same-root panel only. Variance of B minus A under separate exploration vs independent snapshots. Paired variances average over targets, without pooling target means.",
        },
        "counts": dict(Counter(x["panel"] for x in panel)),
        "summary": list(summarize(requests, changes)), "panel": panel,
        "requests": requests, "changes": changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "inputs")
    parser.add_argument("--plans", type=Path, default=BASE / "results" / "plans.json")
    parser.add_argument("--out", type=Path, default=BASE / "results" / "twolayer.json")
    args = parser.parse_args()
    raw = args.plans.read_bytes()
    result = experiment(args.data, json.loads(raw))
    result["config"]["plans_sha256"] = hashlib.sha256(raw).hexdigest()
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"counts": result["counts"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
