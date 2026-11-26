"""Replay audits over nested, equal-elapsed-time windows on three observed logs.

The first fifth of elapsed time supplies the fixed capped-degree feature for
all subsequent transitions. The remaining four fifths are split into 4 and
8 nested windows. Integer cut points never divide equal timestamps. All
denominators are finite workload counts. Repeated observations can share IDs.
"""

import argparse
import bisect
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ARTIFACT))
from histograms import endpoints, get_hist, grouped_problem, solve_group


FILES = ("CollegeMsg.txt.gz", "email-Eu-core-temporal.txt.gz", "sx-mathoverflow-a2q.txt.gz")
FANOUTS = (2, 4, 8)
QUARTERS = (1, 2, 3)


def read_log(path):
    events = []
    loops = 0
    with gzip.open(path, "rt", encoding="ascii") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith(("#", "%")):
                continue
            source, target, time = map(int, line.split()[:3])
            if source == target:
                loops += 1
            else:
                events.append((source, target, time))
    return events, loops


def cut_snapshots(events):
    first, last = min(t for _, _, t in events), max(t for _, _, t in events)
    duration = last + 1 - first
    bounds = [first + (j * duration + 9) // 10 for j in range(2, 11)]
    if len(set(bounds)) != 9 or bounds[0] <= first:
        raise ValueError("Elapsed span is too short for distinct nonempty-duration windows.")
    calibration = defaultdict(set)
    fine = [defaultdict(set) for _ in range(8)]
    event_counts = [0] * 8
    warm_count = 0
    for source, target, time in events:
        window = bisect.bisect_right(bounds, time) - 1
        if window < 0:
            calibration[source].add(target)
            warm_count += 1
        else:
            fine[window][source].add(target)
            event_counts[window] += 1
    if sum(event_counts) + warm_count != len(events):
        raise ArithmeticError("Events were dropped during partitioning")
    coarse = []
    for i in range(0, 8, 2):
        a, b = fine[i:i + 2]
        coarse.append({u: a.get(u, set()) | b.get(u, set()) for u in a.keys() | b.keys()})
    targets = {v for graph in fine for neighbors in graph.values() for v in neighbors}
    feature = {v: min(31, len(calibration.get(v, ()))) for v in targets}
    provenance = dict(start=first, end_exclusive=last + 1, fine_bounds=bounds,
                      nonloop_events=len(events), calibration_events=warm_count,
                      calibration_sources=len(calibration), analysis_targets=len(targets),
                      zero_score_targets=sum(y == 0 for y in feature.values()),
                      fine_event_counts=event_counts)
    return {4: coarse, 8: fine}, feature, provenance


def per_case(ha, hb, hc, k):
    record = endpoints(ha, hb, hc, k)
    cols = ("mass_den", "free_copy_num", "max_copy_num", "min_var_num",
            "endpoint_var_num", "var_den", "min_var", "endpoint_var", "max_copy", "free_copy")
    row = {s: record[s] for s in cols}
    row["penalty"] = int(row["min_var_num"] < row["endpoint_var_num"])
    row["mid_fields_source"] = "not_evaluated"
    for j in QUARTERS:
        row[f"var_q{j}"] = None
    if k != 2:
        return row
    problem = None
    solved = []
    for j in QUARTERS:
        # Exact rational capacity test for the horizontal part of the frontier.
        if 4 * row["free_copy_num"] >= j * row["max_copy_num"]:
            cost = row["min_var"]
        else:
            if problem is None:
                problem = grouped_problem(ha, hb, hc, k)
            cost, _ = solve_group(problem, j * row["max_copy"] / 4)
            solved.append(str(j))
        row[f"var_q{j}"] = cost
    row["mid_fields_source"] = "LP_quarters_" + "".join(solved) if solved else "free_threshold"
    costs = [row["min_var"], *(row[f"var_q{j}"] for j in QUARTERS), row["endpoint_var"]]
    increments = [y - x for x, y in zip(costs, costs[1:])]
    tol = 2e-7 * max(1., *costs)
    if min(increments) < -tol or any(y < x - tol for x, y in zip(increments, increments[1:])):
        raise ArithmeticError(f"Frontier grid violates monotonicity or convexity: {costs}")
    return row


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def summarize(rows):
    changed = [r for r in rows if r["changed"] and r["max_copy_num"] > 0]
    ratio_rows = [r for r in changed if r["min_var_num"] > 0]
    increases = [(r["endpoint_var_num"] - r["min_var_num"]) / r["min_var_num"] for r in ratio_rows]
    result = dict(eligible=len(rows), changed_replayable=len(changed),
                  positive_base_for_ratio=len(increases),
                  median_relative_variance_increase=statistics.median(increases) if increases else None,
                  sum_strict_penalty=sum(r["penalty"] for r in rows),
                  half_requirement_strict=sum(2*r["free_copy_num"] < r["max_copy_num"] for r in rows))
    for metric in ("max_copy", "free_copy", "min_var", "var_q1", "var_q2", "var_q3", "endpoint_var"):
        result["mean_" + metric] = mean(r[metric] for r in rows if r[metric] is not None)
    return result


def audit_file(path):
    events, loops = read_log(path)
    grids, feature, meta = cut_snapshots(events)
    meta["removed_self_events"] = loops
    meta["source_file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    natural, cross, fixed = [], [], []
    all_rows = []
    by_node = {}
    bounds = meta["fine_bounds"]
    for nwin, windows in grids.items():
        step = 8 // nwin
        for j, (a, b) in enumerate(zip(windows, windows[1:]), start=1):
            boundary = bounds[step * j]
            group = defaultdict(list)
            present = a.keys() & b.keys()
            for node in sorted(present):
                old, new = a[node], b[node]
                sizes = [k for k in FANOUTS if k <= min(len(old), len(new))]
                if not sizes:
                    continue
                shared = len(old & new)
                tables = get_hist(old, new, feature, sizes)
                for k in sizes:
                    ha, hb, hc = (h[k] for h in tables)
                    row = dict(dataset=path.name, windows=nwin, transition=j,
                               boundary=boundary, node=node, k=k, degree_old=len(old),
                               degree_new=len(new), overlap=shared, changed=int(old != new),
                               **per_case(ha, hb, hc, k))
                    group[k].append(row)
                    by_node[nwin, j, k, node] = row
                    all_rows.append(row)
            for k in FANOUTS:
                natural.append(dict(dataset=path.name, windows=nwin, transition=j, k=k,
                                    previous_start=bounds[(j-1)*step], boundary=boundary,
                                    next_end=bounds[(j+1)*step], old_sources=len(a),
                                    new_sources=len(b), common_sources=len(present),
                                    union_sources=len(a.keys() | b.keys()), **summarize(group[k])))

    # A vertex eligible in both constituent fine windows must be eligible in
    # the enclosing coarse windows. Compare the exact same vertices per boundary.
    for k in FANOUTS:
        fine_ids = []
        for j in range(1, 8):
            fine_ids.append({r["node"] for r in all_rows if r["windows"] == 8
                             and r["transition"] == j and r["k"] == k})
        for j in range(1, 4):
            ids = sorted(fine_ids[2*j-1])
            fine = [by_node[8, 2*j, k, n] for n in ids]
            coarse = [by_node[4, j, k, n] for n in ids]
            out = dict(dataset=path.name, boundary=bounds[2*j], coarse_transition=j,
                       fine_transition=2*j, k=k, matched_nodes=len(ids))
            for label, rows in (("fine", fine), ("coarse", coarse)):
                out.update({label+"_"+key: val for key, val in summarize(rows).items()})
            for field in ("max_copy", "free_copy", "min_var", "var_q2", "endpoint_var"):
                out["mean_coarse_minus_fine_" + field] = mean(
                    a[field]-b[field] for a,b in zip(coarse,fine) if a[field] is not None)
            cross.append(out)
        # Complete-observation panel controls anchor composition across all
        # seven successive fine transitions, conditional on persistent activity.
        complete = sorted(set.intersection(*fine_ids))
        for j in range(1, 8):
            rows = [by_node[8, j, k, n] for n in complete]
            fixed.append(dict(dataset=path.name, transition=j, boundary=bounds[j], k=k,
                              **summarize(rows)))
    return all_rows, natural, cross, fixed, meta


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ARTIFACT / "inputs")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "temporal_results")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = {name: [] for name in ("cases", "transitions", "matched_boundaries", "persistent_panel")}
    metadata = {}
    for filename in FILES:
        cases, natural, cross, fixed, info = audit_file(args.data_dir / filename)
        for dest, data in zip(output.values(), (cases, natural, cross, fixed)):
            dest.extend(data)
        metadata[filename] = info
        print(filename, "eligible node-fanout-transition rows", len(cases), flush=True)
    for name, rows in output.items():
        write_csv(args.out_dir / (name + ".csv"), rows)
    meta = dict(design=__doc__.strip(), k=FANOUTS, intermediate_replay_fractions_at_k2=[.25,.5,.75],
                endpoint_counts_exact=True, interior_solver="HiGHS, frozen-score grouped transport",
                window_convention="integer seconds, [left,right), tmax+1 ends observation",
                files={name: len(rows) for name, rows in output.items()}, data=metadata)
    (args.out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
