"""Download pinned public sources and prepare separate model/evaluator inventories."""
import argparse
import json
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.experiments.public_data import (fetch_source, prepare_canitedit, prepare_codeeditorbench,
    prepare_spider_derived, prepare_swe_lite, prepare_terraform_derived, registry, write_prepared)
from scopelock.experiments.public_data import evaluate_terraform_edit, evaluate_canitedit_candidate
from scopelock.experiments.common import append_record, sha256_file, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/v2_public"))
    p.add_argument("--datasets", nargs="+", choices=["canitedit", "codeeditorbench", "swe_lite", "spider", "terraform"],
                   default=["canitedit", "codeeditorbench", "swe_lite", "spider", "terraform"])
    p.add_argument("--download", action="store_true")
    p.add_argument("--spider-db-root", type=Path)
    p.add_argument("--terraform-executable", type=Path, help="Optional pinned binary for real isolated validation controls")
    p.add_argument("--validate-canitedit", action="store_true", help="Execute gold/unchanged functional controls without model inference")
    p.add_argument("--oracle-python", help="Trusted CPU-only test interpreter")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    relevant = ["scopelock/experiments/public_data.py", "scopelock/experiments/common.py",
                "scopelock/pdg.py", "scopelock/effect_analysis.py", "scripts/prepare_public_benchmarks.py"]
    source_files = {name: sha256_file(root / name) for name in relevant if (root / name).exists()}
    sources = registry()["sources"]
    tasks, fixtures, counts, used = [], {}, {}, {}
    def fetch(name):
        path = fetch_source(name, args.cache, sources, args.download)
        used[name] = sources[name]
        return path
    def add(result, name):
        rows, oracle, *detail = result
        tasks.extend(rows)
        if set(fixtures) & set(oracle):
            raise ValueError("Duplicate native task IDs")
        fixtures.update(oracle)
        if detail:
            counts[name] = detail[0]
        print(name, len(rows), "prepared task rows", flush=True)
    if "canitedit" in args.datasets:
        can_tasks, can_fixtures = prepare_canitedit(fetch("canitedit"))
        add((can_tasks, can_fixtures), "canitedit")
        if args.validate_canitedit:
            from scopelock.experiments.sandbox import oracle_runtime
            controls_path = args.out / "canitedit_controls.jsonl"
            if controls_path.exists():
                raise FileExistsError("Preserve previous control records; choose a fresh --out directory")
            controls_path.parent.mkdir(parents=True, exist_ok=True)
            oracle_files = {name: sha256_file(root / name) for name in [
                "scopelock/experiments/worker.py", "scopelock/experiments/sandbox.py"]}
            records = []
            for index, task in enumerate(can_tasks, 1):
                fixture = can_fixtures[task["oracle_ref"]]
                for label, candidate in [("unchanged", task["original_source"]), ("gold", fixture["gold_source"])]:
                    record = {"task_id": task["task_id"], "control": label,
                              "result": evaluate_canitedit_candidate(fixture, candidate, args.oracle_python)}
                    records.append(record)
                    append_record(controls_path, record)
                if index % 10 == 0:
                    print("CanItEdit controls", index, "/", len(can_tasks), flush=True)
            oracle_unchanged = oracle_files == {name: sha256_file(root / name) for name in oracle_files}
            write_json(args.out / "canitedit_controls.summary.json", {
                "evidence_kind": "oracle_controls_not_model_outputs", "native_programs": len(can_tasks),
                "gold_target_pass": sum(r["result"]["target_pass"] for r in records if r["control"] == "gold"),
                "unchanged_target_pass": sum(r["result"]["target_pass"] for r in records if r["control"] == "unchanged"),
                "oracle_environment": oracle_runtime(args.oracle_python), "source_files_sha256": source_files,
                "oracle_files_sha256": oracle_files, "oracle_files_unchanged_during_run": oracle_unchanged,
                "audit_status": "development_preflight_not_final_protocol",
                "control_failures": [{"task_id": r["task_id"], "control": r["control"], "result": r["result"]}
                    for r in records if r["control"] == "gold" and not r["result"]["target_pass"]]})
    if "codeeditorbench" in args.datasets:
        for name in ("code_debug_plus", "code_polishment_plus", "code_switch_plus"):
            add(prepare_codeeditorbench(fetch(name), name), name)
    if "swe_lite" in args.datasets:
        for name, split in [("swe_lite_dev", "development"), ("swe_lite_test", "test")]:
            add(prepare_swe_lite(fetch(name), split), name)
    if "spider" in args.datasets:
        for name, split in [("spider_train", "development"), ("spider_validation", "test")]:
            add(prepare_spider_derived(fetch(name), split, args.spider_db_root), name)
    if "terraform" in args.datasets:
        tf_tasks, tf_fixtures = prepare_terraform_derived(fetch("terraform_chain"), fetch("terraform_null"))
        add((tf_tasks, tf_fixtures), "terraform")
        fetch("terraform_license")
        if args.terraform_executable:
            toolchain = registry()["toolchains"]["terraform_linux_amd64"]
            if sha256_file(args.terraform_executable) != toolchain["binary_sha256"]:
                raise ValueError("Terraform binary differs from the pinned official build")
            records = []
            for task in tf_tasks:
                fixture = tf_fixtures[task["oracle_ref"]]
                for label, candidate in [("unchanged", task["original_source"]), ("gold", fixture["gold_source"])]:
                    result = evaluate_terraform_edit(task["original_source"], candidate, fixture, str(args.terraform_executable.resolve()))
                    records.append({"task_id": task["task_id"], "control": label, "result": result})
            write_json(args.out / "terraform_controls.json", {"evidence_kind": "oracle_controls_not_model_outputs",
                "terraform_version": json.loads(subprocess.check_output([str(args.terraform_executable.resolve()), "version", "-json"], text=True)),
                "binary_provenance": toolchain, "records": records})
    if source_files != {name: sha256_file(root / name) for name in source_files}:
        raise RuntimeError("Preparation source changed during audit; rerun after graph implementation stabilizes")
    report = write_prepared(args.out, tasks, fixtures, used, {"native_counts": counts,
        "source_files_sha256": source_files, "audit_status": "in_progress_until_V2_independent_review_and_protocol_freeze"})
    print(json.dumps({k: v for k, v in report.items() if k not in ("source_provenance", "duplicate_rows")}, indent=2))


if __name__ == "__main__":
    main()
