#!/usr/bin/env python3
"""Prepare pinned data and run static parsing only; never evaluate code/tests."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revised"))
from scopelock import public_datasets as public
from scopelock import sandbox_runner as sandbox
from scopelock.dataset_provenance import DATASET_FILES, SPLIT_RULE, validate_group_separation


def forbidden(*_args, **_kwargs):
    raise RuntimeError("Oracle/source execution is prohibited during static enrollment")


public.run_isolated_python_test = forbidden
public.run_sandboxed_python_unit_test = forbidden
sandbox.run_sandboxed_python_unit_test = forbidden


def code_hashes():
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / "revised/scopelock").glob("*.py"))}


def main():
    before = code_hashes()
    out = ROOT / "results/revised"
    out.mkdir(exist_ok=True)
    cache = out / "dataset_cache"
    cache.mkdir(exist_ok=True)
    for repo, spec in DATASET_FILES.items():
        downloaded = ROOT / "results/provenance_http" / ("datasets_" + repo.replace("/", "__") + "_parquet.body")
        target = cache / (repo.replace("/", "__") + "__" + spec["revision"] + ".parquet")
        shutil.copyfile(downloaded, target)
    log = []
    tasks = public.load_public_canitedit_tasks(105, cache_dir=str(cache), audit_log=log)
    tasks += public.load_public_humanevalfix_python_tasks(80, cache_dir=str(cache), audit_log=log)
    tasks += public.build_industrial_and_derived_multidomain_suite(30)
    separation_error = None
    try:
        validate_group_separation(tasks)
    except ValueError as exc:
        separation_error = str(exc)
    counts = collections.Counter((t.metadata["dataset_kind"], t.domain, t.split) for t in tasks)
    groups = collections.defaultdict(set)
    for task in tasks:
        groups[task.metadata["dataset_kind"]].add(task.metadata["group_id"])
    after = code_hashes()
    report = {
        "schema": "scopelock-v2.1-revised-static-enrollment.v1",
        "status": "STATIC_PREPARATION_ONLY_NOT_CAMPAIGN_ENROLLED",
        "source_execution_count": 0, "reference_execution_count": 0, "oracle_execution_count": 0, "live_gpu_rows": 0,
        "source_code_hashes": before, "code_changed_during_preparation": before != after,
        "dataset_files": DATASET_FILES, "split_rule": SPLIT_RULE,
        "selection_rule": "Stable lexical task-ID order then predeclared max accepted count: CanItEdit105, HumanEvalFix80; all synthetic families development-only.",
        "constructed_synthetic_rows_before_dedup": 90,
        "prepared_task_count": len(tasks),
        "prepared_unique_model_inputs": len({t.metadata["input_sha256"] for t in tasks}),
        "unique_groups": {kind: len(values) for kind, values in groups.items()},
        "counts": [{"kind": kind, "domain": domain, "split": split, "tasks": n} for (kind, domain, split), n in sorted(counts.items())],
        "by_dataset": dict(collections.Counter(t.dataset_name for t in tasks)),
        "preparation_events": dict(collections.Counter(item["status"] for item in log)),
        "group_separation_error": separation_error,
        "main_eligible_count": sum(bool(t.metadata.get("main_eligible")) for t in tasks),
        "exclusions": [item for item in log if item["status"].startswith("EXCLUDED")],
        "task_manifest": [{"task_id": t.task_id, "dataset": t.dataset_name, "dataset_revision": t.dataset_revision,
                           "domain": t.domain, "split": t.split, "license": t.license_id,
                           "source_sha256": t.source_sha256, "metadata": t.metadata} for t in tasks],
        "limit": "Static parsing is not oracle calibration, semantic verification, official benchmark scoring, or live-model evaluation. All tasks remain main_eligible=false.",
    }
    (out / "enrollment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ["prepared_task_count", "prepared_unique_model_inputs", "unique_groups", "counts", "preparation_events", "group_separation_error", "main_eligible_count", "code_changed_during_preparation"]}, indent=2))


if __name__ == "__main__":
    main()
