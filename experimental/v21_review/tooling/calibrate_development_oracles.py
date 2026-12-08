"""Calibrate six specified development oracles against the published before/after pairs.

No reference implementation is passed to an editor. The emitted JSON contains
digests and observed oracle outcomes for the development subset only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revised"))
from scopelock.dataset_provenance import DATASET_FILES, source_group_id, split_for_group, validate_data_bytes
from scopelock.sandbox_runner import run_sandboxed_python_unit_test

CONTROLS = {"nuprl/CanItEdit": ("2", "89", "91"),
            "bigcode/humanevalpack": ("Python/101", "Python/104", "Python/128")}


def digest(data):
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def read_controls(repo_id, row):
    if repo_id == "nuprl/CanItEdit":
        return row["before"], row["after"], row["tests"]
    imports = (row["import"] + "\n\n") if row["import"] else ""
    return (imports + row["declaration"] + row["buggy_solution"],
            imports + row["declaration"] + row["canonical_solution"],
            row["test_setup"] + "\n" + row["test"])


def main():
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--canitedit", type=Path, required=True)
    p.add_argument("--humanevalfix", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    records = []
    for (repo_id, ids), path in zip(CONTROLS.items(), (args.canitedit, args.humanevalfix)):
        validate_data_bytes(repo_id, path.read_bytes())
        rows = pq.read_table(path).to_pylist()
        by_id = {str(row.get("task_id", row.get("id"))): row for row in rows}
        for tid in ids:
            source, reference, test = read_controls(repo_id, by_id[tid])
            group = source_group_id(source)
            if split_for_group(group) != "dev":
                raise ValueError(f"Control outside the development split: {tid}")
            outcomes = {}
            for label, program in (("unchanged", source), ("upstream_reference", reference)):
                passed, detail = run_sandboxed_python_unit_test(program, test, timeout_sec=6)
                outcomes[label] = {"passed": passed, "message": detail, "program_sha256": digest(program)}
            records.append({"dataset": repo_id, "revision": DATASET_FILES[repo_id]["revision"],
                            "upstream_id": tid, "split": "dev", "group_id": group,
                            "oracle_sha256": digest(test), **outcomes})
    report = {"kind": "public_development_oracle_calibration", "gpu_generations": 0,
              "isolation": "Linux bubblewrap with read-only system runtime and seccomp",
              "worker_python": subprocess.check_output(["/usr/bin/python3", "--version"], text=True).strip(),
              "scope": "Six purposively selected dependency-free development tasks. No model or final-evaluation scoring.",
              "tasks": len(records), "unchanged_passed": sum(r["unchanged"]["passed"] for r in records),
              "reference_passed": sum(r["upstream_reference"]["passed"] for r in records),
              "records": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print({k: report[k] for k in ("tasks","unchanged_passed","reference_passed")})


if __name__ == "__main__":
    main()
