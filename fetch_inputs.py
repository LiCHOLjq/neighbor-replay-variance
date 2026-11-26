"""Fetch the six original Stanford SNAP input archives and verify their study digests."""

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NAMES = (
    "CollegeMsg.txt.gz",
    "email-Eu-core-temporal.txt.gz",
    "sx-mathoverflow-a2q.txt.gz",
    "email-Eu-core.txt.gz",
    "ca-GrQc.txt.gz",
    "wiki-Vote.txt.gz",
)
SOURCE = "https://snap.stanford.edu/data/"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=ROOT / "artifact" / "inputs")
    parser.add_argument("--verify-only", action="store_true",
                        help="Check an existing input directory without network access.")
    args = parser.parse_args()
    manifest = ROOT / "artifact" / "results" / "inputs.sha256"
    hashes = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        value, filename = line.split()
        hashes[Path(filename).name] = value
    if set(hashes) != set(NAMES):
        raise ValueError("Input manifest differs from the six study archives.")
    if not args.verify_only:
        args.dest.mkdir(parents=True, exist_ok=True)
    for filename in NAMES:
        target = args.dest / filename
        if args.verify_only or target.exists():
            if sha(target) != hashes[filename]:
                raise ValueError(f"Existing input failed SHA-256 verification: {target}")
        else:
            request = urllib.request.Request(SOURCE + filename,
                                             headers={"User-Agent": "graph-replay-reproduction/1.0"})
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(dir=args.dest, suffix=".part", delete=False) as f:
                    temp_path = Path(f.name)
                    with urllib.request.urlopen(request, timeout=90) as response:
                        shutil.copyfileobj(response, f)
                if sha(temp_path) != hashes[filename]:
                    raise ValueError(f"Official download failed the reference SHA-256: {filename}")
                os.replace(temp_path, target)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        print(f"{hashes[filename]}  {filename}")


if __name__ == "__main__":
    main()
