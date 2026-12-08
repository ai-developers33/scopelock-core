"""Fetch the two fixed public data files and verify their byte counts and digests."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revised"))
from scopelock.dataset_provenance import DATASET_FILES, pinned_dataset_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/provenance_http")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as cache:
        for name, spec in DATASET_FILES.items():
            path = pinned_dataset_path(name, cache)
            target = args.out / ("datasets_" + name.replace("/", "__") + "_parquet.body")
            shutil.copyfile(path, target)
            print(name, spec["revision"], spec["sha256"], path.stat().st_size)


if __name__ == "__main__":
    main()
