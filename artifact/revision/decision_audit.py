"""Audit sampled signs and the transfer of free replay floors at fanout two.

Run with Python 3 and the archived CSV files. No LP is solved here. The
decision records use frozen log-bin outdegree. The separate window experiment
uses capped outdegree from the calibration period.

For an optimal score plan q, reserve d_s = min(h_s, q_ss) at each score.
The residual must be ordered, since uncrossing it would preserve the reserved
identities and lower variance. Its two intervals at s both shift left by the
earlier reservations and lose d_s at the right end. Their overlap is thus
(t_s - d_s)_+ where t_s is the unreserved overlap. Hence q_ss = max(t_s, d_s)
and q_ss - t_s = d_s - min(h_s, t_s). Above the free threshold, sum(d_s)
equals the floor, since any slack would permit mixing in a cheaper plan.
Within the free region the unreserved ordered score plan is optimal and
unique. Thus the excess tie probability is (floor - free)_+.

For old and new cumulative masses A_s, B_s through score s, the residual
mass sent from s upward is min(a_s - d_s, (A_s - B_s)_+). Interchanging the
two sides gives the mass arriving at s from above. Neither strict sign can
gain probability relative to floor zero.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean


REVISION = Path(__file__).resolve().parent
LABELS = ("decrease", "neutral", "increase")
POLICIES = ("zero", "maximum")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        if k in result:
            raise ValueError(f"Duplicate record for {k}")
        result[k] = row
    return result


def masses(row):
    den, free, cap = (int(row[field]) for field in ("mass_den", "free_copy_num", "max_copy_num"))
    if den <= 0 or not 0 <= free <= cap <= den:
        raise ValueError(f"Invalid replay masses for {row['dataset']}, {row['node']}")
    return den, free, cap


def decisions():
    # An unchanged neighbor set is characterized by both degrees equaling the overlap.
    cases = index((r for r in read_csv(REVISION.parent / "results/hist/endpoints.csv")
                   if r["k"] == "2" and r["encoding"] == "log2_floor"
                   and not r["old_degree"] == r["overlap"] == r["new_degree"]),
                  lambda r: (r["dataset"], int(r["node"])))
    endpoints = index(read_csv(REVISION / "endpoint_results/per_anchor.csv"),
                      lambda r: (r["dataset"], int(r["anchor"]), r["policy"]))
    half = index((r for r in read_csv(REVISION / "decision_results/per_anchor.csv")
                  if r["policy"] == "half"), lambda r: (r["dataset"], int(r["anchor"])))
    if not cases or set(endpoints) != {(*key, p) for key in cases for p in POLICIES}:
        raise ValueError("Expected both endpoint policies for every changed vertex")
    bounded = {k for k, r in cases.items() if max(int(r["support_old"]), int(r["support_new"])) <= 36}
    if not bounded or set(half) != bounded:
        raise ValueError("Half-ceiling LP records do not match the bounded cohort")

    groups = defaultdict(list)
    errors = defaultdict(list)
    costly = replayable = costly_same = 0
    for key, case in cases.items():
        den, free, cap = masses(case)
        truth = endpoints[(*key, "zero")]["truth"]
        predictions = {}
        for policy in POLICIES:
            row = endpoints[(*key, policy)]
            values = {label: int(row[f"predict_{label}_num"]) for label in LABELS}
            if (row["truth"] != truth or int(row["mass_den"]) != den or int(row["pmax_num"]) != cap
                    or min(values.values()) < 0 or sum(values.values()) != den
                    or int(row["correct_num"]) != values[truth]):
                raise ValueError(f"Inconsistent decision masses for {key}, {policy}")
            predictions[policy] = values
        zero, maximum = predictions["zero"], predictions["maximum"]
        if maximum["neutral"] - zero["neutral"] != cap - free:
            raise ArithmeticError(f"Endpoint tie identity failed for {key}")
        if any(maximum[s] > zero[s] for s in ("decrease", "increase")):
            raise ArithmeticError(f"Strict sign probability rose for {key}")

        if key in half:
            lp = half[key]
            floor = Fraction(cap, 2 * den)
            if lp["truth"] != truth or float(lp["required_replay"]) != float(floor):
                raise ValueError(f"Inconsistent half-ceiling LP record for {key}")
            expected = Fraction(zero["neutral"], den) + max(0, floor - Fraction(free, den))
            error = abs(float(lp["predict_neutral"]) - float(expected))
            if not 0 <= error <= 1e-7:
                raise ArithmeticError(f"Half-ceiling tie identity failed for {key}")
            for s in ("decrease", "increase"):
                if not float(lp[f"predict_{s}"]) <= zero[s] / den + 1e-7:
                    raise ArithmeticError(f"Half-ceiling strict sign probability rose for {key}")
            region = "zero_ceiling" if not cap else "positive_free" if cap <= 2 * free else "costly"
            errors[region].append(error)

        if cap == 0:
            continue
        replayable += 1
        costly += cap > free
        costly_same += cap > free and maximum[truth] == zero[truth]
        # Retain the probabilities as fractions until the final percentages.
        pair = {}
        for p, values in predictions.items():
            pair[p] = {s: Fraction(values[s], den) for s in LABELS}
            pair[p]["accuracy"] = pair[p][truth]
            if truth != "neutral":
                pair[p]["opposite"] = pair[p]["increase" if truth == "decrease" else "decrease"]
        cohorts = ("replayable", "bounded_replayable") if key in bounded else ("replayable",)
        labels = ("all", truth, "nonzero") if truth != "neutral" else ("all", truth)
        for ds in (key[0], "pooled"):
            for group in cohorts:
                for label in labels:
                    groups[ds, group, label].append((truth, pair))

    checks = dict(changed_vertices=len(cases), exact_endpoint_pairs=len(cases),
                  replayable_vertices=replayable, ceiling_above_free=costly,
                  ceiling_above_free_and_accuracy_unchanged=costly_same,
                  half_ceiling_lp_rows=len(half),
                  half_ceiling_max_abs_tie_error=max(max(e) for e in errors.values()),
                  half_ceiling_by_region={g: dict(vertices=len(e), max_abs_tie_error=max(e))
                                          for g, e in sorted(errors.items())})
    return checks, [summarize(*key, group) for key, group in sorted(groups.items())]


def summarize(dataset, group, truth, observations):
    n = len(observations)
    delta = [pair["maximum"]["accuracy"] - pair["zero"]["accuracy"] for _, pair in observations]
    result = dict(dataset=dataset, group=group, truth=truth, vertices=n,
                  accuracy_lower=sum(d < 0 for d in delta), accuracy_same=delta.count(0),
                  accuracy_higher=sum(d > 0 for d in delta),
                  always_decrease_pct=100 * sum(t == "decrease" for t, _ in observations) / n)
    for metric in ("accuracy", "neutral", "opposite", "decrease", "increase"):
        # Opposite direction is defined only in groups excluding neutral truths.
        prefix = f"predict_{metric}" if metric in LABELS else metric
        fields = (f"{prefix}_zero_pct", f"{prefix}_maximum_pct", f"{prefix}_change_pp")
        if metric == "opposite" and truth in ("all", "neutral"):
            result.update(dict.fromkeys(fields, ""))
            continue
        a, b = (100 * mean(pair[p][metric] for _, pair in observations) for p in POLICIES)
        result.update(zip(fields, map(float, (a, b, b - a))))
    return result


def transfer():
    """Carry the fine free probability unchanged to the coarse grid at the same cut."""
    grids = defaultdict(dict)
    for r in read_csv(REVISION / "temporal_results/cases.csv"):
        width, j = int(r["windows"]), int(r["transition"])
        if r["k"] != "2" or (width == 8 and j % 2):
            continue
        key = (r["dataset"], int(r["boundary"]), width, j)
        source = int(r["node"])
        if source in grids[key]:
            raise ValueError(f"Duplicate window record for {key}, {source}")
        den, free, cap = masses(r)
        grids[key][source] = (Fraction(free, den), Fraction(cap, den))

    # The boundary table also lists cuts with no eligible fine-window sources.
    boundaries = index((r for r in read_csv(REVISION / "temporal_results/matched_boundaries.csv")
                        if r["k"] == "2"), lambda r: (r["dataset"], int(r["boundary"])))
    result, total = [], Counter()
    for (ds, timestamp), r in sorted(boundaries.items()):
        j = int(r["coarse_transition"])
        fine = grids.pop((ds, timestamp, 8, 2 * j), {})
        coarse = grids.pop((ds, timestamp, 4, j), {})
        if (int(r["fine_transition"]) != 2 * j or not fine.keys() <= coarse.keys()
                or len(fine) != int(r["matched_nodes"])):
            raise ValueError(f"Incomplete fine/coarse match for {ds}, {timestamp}")
        counts = Counter(matched=len(fine), positive_fine_free=0, infeasible=0, costly=0, free=0)
        for source, (floor, _) in fine.items():
            if not floor:
                continue
            free, cap = coarse[source]
            counts["positive_fine_free"] += 1
            counts["infeasible" if floor > cap else "costly" if floor > free else "free"] += 1
        result.append(dict(dataset=ds, boundary=timestamp, coarse_transition=j, **counts))
        total.update(counts)
    if grids or not total["matched"]:
        raise ValueError("Window records and shared boundaries disagree")
    result.append(dict(dataset="pooled", boundary="", coarse_transition="", **total))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=REVISION / "audit_results")
    out = parser.parse_args().out_dir
    checks, rows = decisions()
    transfers = transfer()
    report = dict(fanout=2, tie_checks=checks,
                  half_ceiling="The archived LP floor is half the ceiling. Positive free floors "
                               "are at or below the free threshold. Costly floors exceed it.",
                  direction="Equally weighted vertices. Changes are maximum minus zero in percentage points. "
                            "Opposite is defined only for nonzero truths.",
                  transfer="Each positive fine-window free probability becomes an absolute coarse-window floor. "
                           "Cases are matched source-boundary pairs. Sources can recur across boundaries.")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "direction.csv", rows)
    write_csv(out / "transfer.csv", transfers)
    (out / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(checks, indent=2))
    print(json.dumps(transfers[-1]))


if __name__ == "__main__":
    main()
