"""Check all changed, replayable median-split cases at fanout eight.

Use exact fractions for requested floors. The check covers feasibility and
shape on a finite grid. It supplies no independent optimum at an interior point.
"""
import argparse
import csv
import json
import math
import platform
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import histograms as h
from experiment import load_snapshots


def audit(data_dir, reference):
    k = 8
    with reference.open(encoding="utf-8", newline="") as f:
        expected = {(r["dataset"], r["encoding"], int(r["node"])): r
                    for r in csv.DictReader(f)
                    if int(r["k"]) == k and int(r["common_batches"]) and r["stratum"] != "identical"}
    checks, total = [], Counter()
    for ds in sorted({key[0] for key in expected}):
        snapshots, _ = load_snapshots(data_dir / ds, 1729)
        _, old, new = next(s for s in snapshots if s[0] == "temporal_halves")
        nodes = sorted(u for u in old.keys() & new.keys()
                       if old[u] != new[u] and len(old[u] & new[u]) >= k)
        for enc in ("log2_floor", "cap31"):
            routes = Counter()
            for node in nodes:
                a, b = old[node], new[node]
                degrees = {v: len(old.get(v, ())) for v in a | b}
                f = {v: (d+1).bit_length()-1 if enc == "log2_floor" else min(31, d)
                     for v, d in degrees.items()}
                problem = h.grouped_problem(*(x[k] for x in h.get_hist(a, b, f, [k])), k)
                e, row = problem.endpoints, expected.pop((ds, enc, node))
                for key in ("mass_den", "max_copy_num", "free_copy_num",
                            "min_var_num", "endpoint_var_num", "var_den"):
                    if e[key] != int(row[key]):
                        raise ArithmeticError((ds, enc, node, key))
                ceiling = Fraction(e["max_copy_num"], e["mass_den"])
                values = [e["min_var"]]
                for quarter in (1, 2, 3):
                    r = ceiling*quarter/4
                    value, actual, branch = h.solve_group_with_branch(problem, r)
                    routes[branch] += 1
                    if not (math.isfinite(value) and math.isfinite(actual)
                            and float(r)*(1-1e-7) <= actual <= float(ceiling)*(1+1e-7)):
                        raise ArithmeticError((ds, enc, node, quarter, value, actual))
                    values.append(value)
                values.append(e["endpoint_var"])
                changes = np.diff(values)
                tol = 2e-7 * max(1., *values)
                if min(changes) < -tol or min(np.diff(changes)) < -tol:
                    raise ArithmeticError((ds, enc, node, values))
            total.update(routes)
            checks.append(dict(dataset=ds, encoding=enc, vertices=len(nodes), branches=dict(routes)))
            print(ds, enc, len(nodes), dict(routes), flush=True)
    if expected or sum(total.values()) != 2802:
        raise ArithmeticError("Fanout-eight cohort mismatch")
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                fanout=k, fractions=["1/4", "1/2", "3/4"], grid_points=sum(total.values()),
                branches=dict(total), checks=checks, independent_interior_oracle=False,
                tests=["exact endpoint fields", "solver feasibility", "attainable replay range",
                       "grid monotonicity and convexity within tolerance"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT/"inputs")
    parser.add_argument("--reference", type=Path, default=ROOT/"results/hist/endpoints.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.data_dir, args.reference)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    print(result["branches"])
