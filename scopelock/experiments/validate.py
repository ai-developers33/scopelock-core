"""Check gold, unchanged-source and mutation controls without model inference."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .common import append_record, code_identity, environment, read_jsonl, sha256_file, write_json
from .sandbox import evaluate_isolated


def validate_dataset(root: Path, out: Path, workers=2, timeout=30, limit=None):
    source_identity = code_identity(Path(__file__).resolve().parents[2])
    tasks = read_jsonl(root / "tasks.jsonl")
    fixtures = json.loads((root / "evaluator.json").read_text())
    # Instruction views share the same program and tests; validate each group once.
    groups = {}
    for task in tasks:
        key = task["group_id"] if task["dataset"] == "canitedit" else task["task_id"]
        groups.setdefault(key, task)
    selected = list(groups.values())[:limit]
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = []
    for task in selected:
        fixture = fixtures[task["oracle_ref"]]
        for control, candidate in [("gold", fixture["gold_source"]), ("unchanged", task["original_source"])]:
            jobs.append((task, control, candidate, fixture))
        if task["dataset"] == "legacy_deduplicated":
            from scopelock.pdg import extract_pdg
            pdg = extract_pdg(fixture["gold_source"], task["domain"])
            for uid, text in fixture.get("collateral_mutations", {}).items():
                unit = pdg.units[uid]
                candidate = fixture["gold_source"][:unit.start_char] + text + fixture["gold_source"][unit.end_char:]
                jobs.append((task, "collateral:" + uid, candidate, fixture))
    def run(job):
        task, control, candidate, fixture = job
        safe_fixture = {k: v for k, v in fixture.items() if k not in ("gold_source", "collateral_mutations")}
        return {"task_id": task["task_id"], "group_id": task["group_id"], "domain": task["domain"],
                "control": control, "result": evaluate_isolated({"candidate": candidate, "fixture": safe_fixture}, timeout)}
    out.write_text("")
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(run, jobs), 1):
            records.append(result)
            append_record(out, result)
            if i % 25 == 0:
                print(f"{root.name}: {i}/{len(jobs)} oracle controls", flush=True)
    gold = [r for r in records if r["control"] == "gold"]
    unchanged = [r for r in records if r["control"] == "unchanged"]
    mutated = [r for r in records if r["control"].startswith("collateral:")]
    final_source = code_identity(Path(__file__).resolve().parents[2])
    if final_source["source_sha256"] != source_identity["source_sha256"]:
        raise RuntimeError("Source changed during oracle validation; rerun from an immutable checkout")
    report = {"dataset": root.name, "groups_checked": len(selected), "control_runs": len(records),
              "source": source_identity, "environment": environment(),
              "tasks_sha256": sha256_file(root / "tasks.jsonl"), "evaluator_sha256": sha256_file(root / "evaluator.json"),
              "gold_target_pass": sum(r["result"].get("target_pass", False) for r in gold),
              "gold_joint_success": sum(r["result"].get("joint_success", False) for r in gold),
              "unchanged_target_pass": sum(r["result"].get("target_pass", False) for r in unchanged),
              "collateral_controls": len(mutated),
              "collateral_detected": sum(r["result"].get("preservation_pass") is False for r in mutated),
              "statuses": dict(Counter(r["result"]["status"] for r in records)),
              "gold_failures": [{"task_id": r["task_id"], "result": r["result"]} for r in gold
                                if not r["result"].get("target_pass")],
              "note": "Oracle controls only. These are not LLM performance measurements."}
    write_json(out.with_suffix(".summary.json"), report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    validate_dataset(a.data, a.out, a.workers, a.timeout, a.limit)


if __name__ == "__main__":
    main()
