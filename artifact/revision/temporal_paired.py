"""Summarize per-source changes at the first shared Email-Eu time boundary."""

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from fractions import Fraction
from pathlib import Path


DATASET = "email-Eu-core-temporal.txt.gz"
FANOUT = 2
COARSE = (4, 1)
FINE = (8, 2)


def direction(value):
    if value > 0:
        return "up"
    if value < 0:
        return "down"
    return "same"


def paired_summary(cases):
    records = {COARSE: {}, FINE: {}}
    boundaries = set()
    for row in cases:
        if row["dataset"] != DATASET or int(row["k"]) != FANOUT:
            continue
        grid = (int(row["windows"]), int(row["transition"]))
        if grid not in records:
            continue
        source = int(row["node"])
        if source in records[grid]:
            raise ValueError(f"Duplicate source {source} in grid {grid}")
        den = int(row["mass_den"])
        free = int(row["free_copy_num"])
        ceiling = int(row["max_copy_num"])
        if not 0 <= free <= ceiling <= den or den <= 0:
            raise ValueError(f"Invalid endpoint counts for source {source}")
        records[grid][source] = (Fraction(ceiling, den), Fraction(free, den))
        boundaries.add(int(row["boundary"]))

    coarse, fine = records[COARSE], records[FINE]
    if len(boundaries) != 1 or not fine or not fine.keys() <= coarse.keys():
        raise ValueError("Expected one common boundary and all fine-eligible sources in the coarse grid")
    differences = [
        (coarse[s][0] - fine[s][0], coarse[s][1] - fine[s][1])
        for s in sorted(fine)
    ]
    changes = {}
    for name, values in zip(("ceiling", "free"), zip(*differences)):
        mean = 100 * statistics.mean(values)
        median = 100 * statistics.median(values)
        changes[name] = {
            "mean_percentage_points": float(mean),
            "median_percentage_points": float(median),
            "exact_mean_percentage_points": str(mean),
            "exact_median_percentage_points": str(median),
        }
    quadrants = Counter(
        f"{direction(ceiling)}_ceiling_{direction(free)}_free"
        for ceiling, free in differences
    )
    return {
        "dataset": DATASET,
        "fanout": FANOUT,
        "coarse_windows": COARSE[0],
        "coarse_transition": COARSE[1],
        "fine_windows": FINE[0],
        "fine_transition": FINE[1],
        "boundary": boundaries.pop(),
        "coarse_eligible_sources": len(coarse),
        "matched_sources": len(fine),
        "difference": "coarse minus fine on identical vertex IDs",
        "changes": changes,
        "joint_directions": dict(sorted(quadrants.items())),
        "rising_ceiling_and_falling_free": quadrants["up_ceiling_down_free"],
    }


def main():
    base = Path(__file__).resolve().parent / "temporal_results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=base / "cases.csv")
    parser.add_argument("--out", type=Path, default=base / "paired_first_email.json")
    args = parser.parse_args()
    with args.cases.open(encoding="utf-8", newline="") as f:
        summary = paired_summary(csv.DictReader(f))
    with args.cases.open("rb") as f:
        summary["cases_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Matched {summary['matched_sources']} sources at timestamp {summary['boundary']}.")


if __name__ == "__main__":
    main()
