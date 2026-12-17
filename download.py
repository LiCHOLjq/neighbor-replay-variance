"""Fetch the three SNAP inputs or verify existing byte-identical copies."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from twolayer import INPUTS


def acquire(folder, filename, digest, offline):
    target = folder / filename
    if target.exists() or offline:
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError(f"{filename}: existing SHA-256 {actual}, expected {digest}")
        print("verified", filename, actual)
        return
    url = "https://snap.stanford.edu/data/" + filename
    with urlopen(url, timeout=120) as response:
        payload = response.read()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != digest:
        raise ValueError(f"{url}: SHA-256 {actual}, expected {digest}. No file written.")
    with target.open("xb") as dest:
        dest.write(payload)
    print("saved", filename, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("inputs"))
    parser.add_argument("--offline", action="store_true", help="verify local files only")
    args = parser.parse_args()
    if not args.offline:
        args.data.mkdir(parents=True, exist_ok=True)
    for filename, digest in INPUTS.values():
        acquire(args.data, filename, digest, args.offline)
