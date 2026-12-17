"""Recover the six archived JSON records from the three verified SNAP inputs.

Use a private working copy. The public neighbor labels for each target are
the sorted ranks in its union minus the union size, i.e. -size through -1.
Downstream labels -101 and -102 belong to a separate per-target namespace.
Neither set of labels denotes graph IDs. Original event files are not bundled.
The restored records contain actual graph adjacencies. Do not publish them.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from twolayer import INPUTS, read_graph, select_roots

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
ORIGINAL = {
    "plans": "6ffdcd192ed45e7a71de739b241c414adb7cc46fd4a70d9942985d65f73a65e5",
    "service": "26c479fcabc137bb9b5079af3c92857d281f2c3dd45cfbcf10f76e105e6611a9",
    "service_extension": "7e6d3cb52918b205b0ea35fd26b8185f21285e68829092d62cd4512e679c2fc8",
    "twolayer": "1a353f2b05f55dfb0049b0ce2a0e0fb8f3554235407ea4a9f33fdca24a258e0e",
    "floor_response": "1789063a3c5dd8e0732f335f5b698b5096761304c798144f386f3923a4c677ea",
    "revision_audit": "0b3f4100ae7b089363bffbf07e5b4485652fb033cd17ce12bbcb6be87322fafa",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(name, data):
    if name == "plans":
        return json.dumps(data, allow_nan=False).encode()
    layout = {"separators": (",", ":")} if name == "service_extension" else {"indent": 2}
    return (json.dumps(data, allow_nan=False, **layout) + "\n").encode()


def link_plans(records, old, new):
    for name in ("service", "service_extension", "twolayer", "floor_response"):
        meta = records[name].get("config", records[name])
        if meta["plans_sha256"] != old:
            raise ValueError(f"{name}.json does not reference the supplied plans")
        meta["plans_sha256"] = new


def replace_roots(records, lookup):
    two = records["twolayer"]
    for row in two["panel"]:
        for key in ("r_A", "r_B"):
            if row[key] is not None:
                row[key] = lookup[row["dataset"], row["u"]][row[key]]
    for row in two["requests"]:
        if row["role"] == "r":
            row["root"] = lookup[row["dataset"], row["u"]][row["root"]]
    for row in two["changes"] + records["revision_audit"]["root_u"]["cases"]:
        dataset = row.get("dataset", row.get("graph"))
        row["r"] = lookup[dataset, row["u"]][row["r"]]


def restore(data, records):
    roots = {}
    for name, (filename, checksum) in INPUTS.items():
        graphs, _ = read_graph(data / filename, checksum)
        for panel in (records["plans"], records["service_extension"]["half_plans"]):
            for row in panel:
                if row["dataset"] != name:
                    continue
                u = row["node"]
                ids = sorted(graphs[0][u] | graphs[1][u])
                for side in "AB":
                    for pair in row[side]:
                        if not -len(ids) <= pair[0] < 0:
                            raise ValueError("Expected local rank labels in both plans")
                        pair[0] = ids[pair[0]]
                if (name, u) not in roots:
                    chosen = select_roots(name, graphs, u)
                    mapping = {}
                    for field in ("r_A", "r_B"):
                        v = chosen[field]
                        if v is not None and v not in mapping.values():
                            mapping[-101 - len(mapping)] = v
                    roots[name, u] = mapping
    replace_roots(records, roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "inputs")
    args = parser.parse_args()
    files = {k: RESULTS / (k + ".json") for k in ORIGINAL}
    before = {k: f.read_bytes() for k, f in files.items()}
    if all(digest(b) == ORIGINAL[k] for k, b in before.items()):
        print("The six archived files already contain the original IDs.")
        return
    records = {k: json.loads(b) for k, b in before.items()}
    restore(args.data, records)
    link_plans(records, digest(before["plans"]), ORIGINAL["plans"])
    after = {k: encode(k, v) for k, v in records.items()}
    for k, b in after.items():
        if digest(b) != ORIGINAL[k]:
            raise ValueError(f"Cannot recover archived {k}.json. No files were changed.")
    backup = Path(tempfile.mkdtemp(prefix="local-labels-", dir=BASE))
    for k, f in files.items():
        (backup / f.name).write_bytes(before[k])
    for k, f in files.items():
        f.write_bytes(after[k])
        if digest(f.read_bytes()) != ORIGINAL[k]:
            raise OSError(f"Write failed for {f.name}. Restore from {backup}.")
    print("Restored and verified six original JSON files in results/.")
    print("Backup of the relabeled files:", backup.name)


if __name__ == "__main__":
    main()
