"""Compare a fresh median-split and window run with the archived tables.

The explicit reference LPs can vary in the final floating-point digits. For
integer endpoints and the labeled sign masses we require exact agreement.
"""
import argparse
import csv
import json
import math
import platform
from pathlib import Path

import numpy
import scipy

ROOT = Path(__file__).resolve().parents[1]


def table(path, keys):
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[x] for x in keys)
            if key in rows:
                raise ValueError(("duplicate", path.name, key))
            rows[key] = row
    return rows


def compare(new, ref, keys, fields, differences):
    actual = table(new, keys)
    archived = table(ref, keys)
    if not actual or actual.keys() != archived.keys():
        raise ValueError(("keys differ", new.name))
    errors = dict.fromkeys(differences, 0.0)
    for key, row in actual.items():
        old = archived[key]
        for field in fields:
            if row[field] != old[field]:
                raise ValueError((key, field, row[field], old[field]))
        for label, (a, b, fresh) in differences.items():
            x, y = row[a], (row if fresh else old)[b]
            if x == y == "":
                continue
            value, target = float(x), float(y)
            if not math.isclose(value, target, rel_tol=1e-7, abs_tol=1e-7):
                raise ArithmeticError((key, label, value, target))
            errors[label] = max(errors[label], abs(value-target))
    return dict(rows=len(actual), exact_fields=fields, max_abs_discrepancy=errors)


def audit(hist, endpoints, windows):
    ref = ROOT/"results"/"hist"
    case = ["dataset", "encoding", "node", "k"]
    exact = ["mass_den", "max_copy_num", "free_copy_num", "min_var_num", "endpoint_var_num", "var_den"]
    out = dict(environment=dict(python=platform.python_version(), numpy=numpy.__version__,
                                scipy=scipy.__version__))
    out["census"] = compare(hist/"endpoints.csv", ref/"endpoints.csv", case, exact + [
        "support_old", "support_new", "common_batches", "old_scores", "new_scores", "common_id_scores"], {})
    out["batch"] = compare(hist/"comparisons.csv", ref/"comparisons.csv", case+["rho"],
                           ["group_variables", "batch_variables"], {
        "grouped_vs_archived_batch": ("group_var", "batch_var", False),
        "grouped_vs_fresh_batch": ("group_var", "batch_var", True),
        "fresh_vs_archived_batch": ("batch_var", "batch_var", False)})
    out["large"] = compare(hist/"large_frontiers.csv", ref/"large_frontiers.csv", case+["rho"],
                           ["group_variables", "batch_variables"],
                           {"grouped_vs_archived_grouped": ("group_var", "group_var", False)})
    out["directions"] = compare(endpoints/"per_anchor.csv", ROOT/"revision/endpoint_results/per_anchor.csv",
                                ["dataset", "anchor", "policy"],
                                ["truth", "mass_den", "pmax_num", "correct_num", "predict_decrease_num",
                                 "predict_neutral_num", "predict_increase_num", "variance_num", "variance_den"], {})
    out["windows"] = compare(windows/"cases.csv", ROOT/"revision/temporal_results/cases.csv",
                             ["dataset", "windows", "transition", "boundary", "node", "k"], exact,
                             {name: (name, name, False) for name in
                              ("min_var", "endpoint_var", "var_q1", "var_q2", "var_q3")})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hist", "endpoints", "windows", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.hist, args.endpoints, args.windows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    print({k: v["rows"] for k, v in report.items() if "rows" in v})
