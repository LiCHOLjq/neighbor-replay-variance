"""Exact one-draw direction decisions at the two optimal-variance endpoints.

Use the time split, fixed log-bin degree feature, and fanout from change_decision.py.
Every changed degree-eligible vertex is evaluated, so the replayable census and
the original bounded-support LP comparisons are drawn from the same population.
Zero denotes the unconstrained variance minimum. Maximum denotes the variance
minimum after reserving the identity capacity of every common labeled batch.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT))
from experiment import load_snapshots
from histograms import get_hist
from change_decision import FANOUT, FILES, LABELS, MAX_BATCHES, SEED


def sign(value):
    return (value > 0) - (value < 0)


def quantile_outcomes(left, right):
    """Count score-difference signs and squared displacement in integer mass units."""
    rows = sorted((score, mass) for score, mass in left.items() if mass)
    cols = sorted((score, mass) for score, mass in right.items() if mass)
    if any(mass < 0 for _, mass in rows + cols):
        raise ArithmeticError("Negative score mass")
    outcomes = Counter()
    cost = 0
    i = j = used_row = used_col = 0
    while i < len(rows) and j < len(cols):
        x, row_mass = rows[i]
        y, col_mass = cols[j]
        mass = min(row_mass - used_row, col_mass - used_col)
        outcomes[sign(y - x)] += mass
        cost += mass * (y - x)**2
        used_row += mass
        used_col += mass
        if used_row == row_mass:
            i += 1
            used_row = 0
        if used_col == col_mass:
            j += 1
            used_col = 0
    if i != len(rows) or j != len(cols):
        raise ArithmeticError("Unbalanced transport")
    return outcomes, cost


def exact_endpoints(old, new, feature):
    h_old, h_new, h_shared = (table[FANOUT] for table in get_hist(old, new, feature, [FANOUT]))
    n_old, n_new = sum(h_old.values()), sum(h_new.values())
    if (n_old, n_new, sum(h_shared.values())) != tuple(
        math.comb(len(s), FANOUT) for s in (old, new, old & new)
    ):
        raise ArithmeticError("Inconsistent subset counts")
    total = n_old * n_new
    left = Counter({s: count*n_new for s, count in h_old.items()})
    right = Counter({s: count*n_old for s, count in h_new.items()})
    reserve = {s: count*min(n_old, n_new) for s, count in h_shared.items()}
    first, low_cost = quantile_outcomes(left, right)
    signed_sum = sum(s*m for s, m in right.items()) - sum(s*m for s, m in left.items())
    truth = sign(signed_sum)
    truth_delta = Fraction(sum(feature[v] for v in new), len(new))
    truth_delta -= Fraction(sum(feature[v] for v in old), len(old))
    if Fraction(signed_sum, FANOUT * total) != truth_delta:
        raise ArithmeticError("Incorrect marginal means")
    left.subtract(reserve)
    right.subtract(reserve)
    last, high_cost = quantile_outcomes(left, right)
    reserved = sum(reserve.values())
    last[0] += reserved
    rows = []
    for name, outcomes, cost in (("zero", first, low_cost), ("maximum", last, high_cost)):
        if sum(outcomes.values()) != total or cost*total < signed_sum**2:
            raise ArithmeticError("Inconsistent endpoint")
        rows.append(dict(policy=name, truth=LABELS[truth+1], old_batches=n_old, new_batches=n_new,
                         mass_den=total, pmax_num=reserved, correct_num=outcomes[truth],
                         predict_decrease_num=outcomes[-1], predict_neutral_num=outcomes[0],
                         predict_increase_num=outcomes[1],
                         correct_neutral_num=outcomes[0] if truth == 0 else 0,
                         variance_num=cost*total-signed_sum**2, variance_den=(FANOUT*total)**2))
    return rows


def read_references(path):
    refs = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["policy"] in ("zero", "maximum"):
                key = (row["dataset"], int(row["anchor"]), row["policy"])
                if key in refs:
                    raise ValueError("Repeated LP record")
                refs[key] = row
    return refs


def audit_reference(rows, refs):
    errors = defaultdict(float)
    seen = set()
    for row in rows:
        if not row["bounded"]:
            continue
        key = (row["dataset"], row["anchor"], row["policy"])
        ref = refs[key]
        if row["truth"] != ref["truth"]:
            raise ArithmeticError("Reference label mismatch")
        seen.add(key)
        for ref_col, col in (("accuracy", "correct_num"), ("predict_decrease", "predict_decrease_num"),
                             ("predict_neutral", "predict_neutral_num"), ("predict_increase", "predict_increase_num"),
                             ("pmax", "pmax_num"), ("variance", "variance_num")):
            den = row["variance_den"] if ref_col == "variance" else row["mass_den"]
            errors[ref_col] = max(errors[ref_col], abs(row[col]/den - float(ref[ref_col])))
    if seen != set(refs) or len(seen) != 2 * sum(r["bounded"] and r["policy"] == "zero" for r in rows):
        raise ArithmeticError("Incomplete original-LP cross-check")
    if not seen or max(errors.values()) > 1e-8:
        raise ArithmeticError("Failed original-LP cross-check")
    return dict(original_vertices=len(seen)//2, endpoint_rows=len(seen), max_abs_error=dict(errors))


def summarize(rows):
    result = []
    for dataset in (*FILES, "pooled"):
        for subgroup in ("changed", "replayable", "bounded", "bounded_replayable", "outside_bound_replayable"):
            by_policy = defaultdict(list)
            for r in rows:
                if dataset != "pooled" and r["dataset"] != dataset:
                    continue
                replayable = r["pmax_num"] > 0
                include = {"changed": True, "replayable": replayable, "bounded": r["bounded"],
                           "bounded_replayable": r["bounded"] and replayable,
                           "outside_bound_replayable": not r["bounded"] and replayable}
                if include[subgroup]:
                    by_policy[r["policy"]].append(r)
            for policy, selected in by_policy.items():
                n = len(selected)
                counts = Counter(r["truth"] for r in selected)
                def probability(field):
                    return math.fsum(r[field] / r["mass_den"] for r in selected) / n
                result.append(dict(dataset=dataset,group=subgroup,policy=policy,anchors=n,
                                   truth_decrease=counts["decrease"], truth_neutral=counts["neutral"],
                                   truth_increase=counts["increase"],majority_probability=max(counts.values())/n,
                                   accuracy=probability("correct_num"),predict_neutral=probability("predict_neutral_num"),
                                   correct_neutral=probability("correct_neutral_num"),
                                   mean_variance=math.fsum(r["variance_num"]/r["variance_den"] for r in selected)/n))
    return result


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ARTIFACT / "inputs")
    parser.add_argument("--reference", type=Path, default=ARTIFACT / "revision/decision_results/per_anchor.csv")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT / "revision/endpoint_results")
    args = parser.parse_args()
    rows = []
    hashes = {}
    for dataset in FILES:
        path = args.data_dir / dataset
        hashes[dataset] = hashlib.sha256(path.read_bytes()).hexdigest()
        snapshots, _ = load_snapshots(path, SEED)
        _, before, after = next(snapshot for snapshot in snapshots if snapshot[0] == "temporal_halves")
        vertices = {v for g in (before, after) for neighbors in g.values() for v in neighbors}
        features = {v: (1+len(before.get(v, ()))).bit_length()-1 for v in vertices}
        for node in sorted(before.keys() & after.keys()):
            old, new = before[node], after[node]
            if old == new or min(len(old), len(new)) < FANOUT:
                continue
            for r in exact_endpoints(old, new, features):
                rows.append(dict(dataset=dataset, anchor=node, old_degree=len(old), new_degree=len(new),
                                 common=len(old & new), bounded=int(max(r["old_batches"],r["new_batches"]) <= MAX_BATCHES),
                                 **r))
    audit = audit_reference(rows, read_references(args.reference))
    meta = dict(fanout=FANOUT, feature="frozen floor(log2(1 + old outdegree))",
                mass_unit="1 / (old_batches * new_batches)",
                label="sign(full new mean - full old mean), neutral is a class",
                endpoint_rule="Ordered transport; at the ceiling reserve all common labeled-batch capacities, then apply ordered transport to the residual marginals.",
                primary_population="all changed, degree-eligible, replayable vertices",
                source_sha256=hashes, reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                bounded_lp_audit=audit)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "per_anchor.csv", rows)
    write_csv(args.out_dir / "summary.csv", summarize(rows))
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
