"""Export immutable task inputs and separately held evaluator fixtures."""
from __future__ import annotations

import argparse
import ast
import json
import urllib.request
from collections import Counter
from dataclasses import fields
from pathlib import Path

from scopelock.automaton import assemble_spliced_artifact, compile_splice_plan
from scopelock.benchmarks import build_benchmark_suite
from scopelock.pdg import extract_pdg
from .common import digest, environment, sha256_file, write_json, write_jsonl

CANITEDIT_REVISION = "3c07f38b1f9385f3214fcea94d4664c79df0d36a"
CANITEDIT_SHA256 = "9f78b1a2378b96b24d158a6fe83d69aa18e43a360ae3b7d0891c02f660cc6222"
CANITEDIT_URL = ("https://huggingface.co/datasets/nuprl/CanItEdit/resolve/"
                  + CANITEDIT_REVISION + "/data/test-00000-of-00001.parquet")


def export_legacy(out: Path) -> dict:
    groups: dict[str, dict] = {}
    for task in build_benchmark_suite(n_per_domain=200):
        spec = {f.name: getattr(task, f.name) for f in fields(task)
                if f.name not in ("task_id", "verify_fn")}
        spec["gold_closed_units"] = sorted(spec["gold_closed_units"])
        fingerprint = digest(spec)
        if fingerprint not in groups:
            groups[fingerprint] = {"task": task, "spec": spec, "aliases": []}
        groups[fingerprint]["aliases"].append(task.task_id)
    tasks, oracle, duplicates = [], {}, []
    for fp, group in sorted(groups.items()):
        task, spec = group["task"], group["spec"]
        task_id = "legacy_" + fp[:20]
        pdg = extract_pdg(task.original_source, task.domain)
        plan = compile_splice_plan(pdg, task.gold_closed_units)
        gold, _ = assemble_spliced_artifact(plan, {
            i: task.gold_unit_edits[h.unit_ids[0]] for i, h in enumerate(plan.holes)
        })
        tasks.append({
            "task_id": task_id, "dataset": "legacy_deduplicated", "domain": task.domain,
            "group_id": "legacy_family_" + task.domain,
            "split": "development", "style": task.prompt_style,
            "edit_type": "interface" if task.is_interface_edit else "local",
            "original_source": task.original_source, "instruction": task.edit_instruction,
            "specification_sha256": fp, "oracle_ref": task_id,
            "eligible": True, "eligibility_reason": "supported_legacy_generator",
        })
        oracle[task_id] = {"kind": "legacy", "legacy_task_id": task.task_id,
                           "gold_source": gold, "gold_units": sorted(task.gold_closed_units),
                           "collateral_mutations": task.collateral_mutations}
        duplicates.append({"canonical_task_id": task_id, "specification_sha256": fp,
                           "domain": task.domain, "aliases": group["aliases"]})
    counts = Counter(t["domain"] for t in tasks)
    report = {
        "raw_entries": 600, "distinct_specifications": len(tasks), "by_domain": dict(counts),
        "independent_template_groups": 3, "all_legacy_tasks_are_development": True,
        "warning": "Numeric or wording variants are not independent engineering projects.",
        "fingerprint_fields": [f.name for f in fields(build_benchmark_suite(1)[0])
                               if f.name not in ("task_id", "verify_fn")],
        "groups": duplicates,
    }
    write_jsonl(out / "legacy/tasks.jsonl", tasks)
    write_json(out / "legacy/evaluator.json", oracle)
    write_json(out / "legacy/duplicates.json", report)
    return {k: v for k, v in report.items() if k != "groups"}


def _unit_annotations(before: str, after: str) -> dict:
    """Offline eligibility only; gold annotations never go to the model-facing runner."""
    p0, p1 = extract_pdg(before, "python"), extract_pdg(after, "python")
    if not p0.units:
        return {"eligible": False, "reason": "no_existing_top_level_unit", "gold_units": []}
    if set(p0.units) != set(p1.units):
        return {"eligible": False, "reason": "top_level_unit_addition_or_removal", "gold_units": []}
    def non_units(src):
        return [ast.dump(n, include_attributes=False) for n in ast.parse(src).body
                if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    if non_units(before) != non_units(after):
        return {"eligible": False, "reason": "module_statement_or_import_change", "gold_units": []}
    changed = [u for u in p0.unit_order
               if ast.dump(ast.parse(p0.units[u].source_text), include_attributes=False)
               != ast.dump(ast.parse(p1.units[u].source_text), include_attributes=False)]
    return {"eligible": True, "reason": "existing_top_level_unit_edit",
            "gold_units": changed, "unchanged_units": sorted(set(p0.units) - set(changed))}


def import_canitedit(out: Path, parquet: Path | None = None) -> dict:
    import pyarrow.parquet as pq
    root = out / "canitedit"
    root.mkdir(parents=True, exist_ok=True)
    if parquet is None:
        parquet = root / "source.parquet"
        if not parquet.exists():
            with urllib.request.urlopen(CANITEDIT_URL, timeout=60) as response:
                parquet.write_bytes(response.read())
    if sha256_file(parquet) != CANITEDIT_SHA256:
        raise ValueError("CanItEdit source digest differs from pinned release")
    rows = pq.read_table(parquet).to_pylist()
    if len(rows) != 105:
        raise ValueError("Expected 105 original CanItEdit programs")
    tasks, oracle, eligibility = [], {}, []
    for row in rows:
        annotations = _unit_annotations(row["before"], row["after"])
        imports = set()
        for field in ("before", "after", "tests"):
            for node in ast.walk(ast.parse(row[field])):
                if isinstance(node, ast.Import):
                    imports.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.add(node.module.split(".")[0])
        group = f"canitedit_{row['id']}"
        eligibility.append({"group_id": group, "name": row["name"], **annotations,
                            "imports": sorted(imports), "taxonomy": row["taxonomy"]})
        for style in ("descriptive", "lazy"):
            task_id = group + "_" + style
            tasks.append({
                "task_id": task_id, "dataset": "canitedit", "domain": "python",
                "group_id": group, "split": "test", "style": style,
                "edit_type": row["taxonomy"]["change_kind"], "original_source": row["before"],
                "instruction": row["instruction_" + style], "oracle_ref": task_id,
                "eligible": annotations["eligible"], "eligibility_reason": annotations["reason"],
                "source_revision": CANITEDIT_REVISION,
            })
            oracle[task_id] = {"kind": "canitedit", "gold_source": row["after"],
                               "tests": row["tests"], **annotations,
                               "original_source": row["before"], "imports": sorted(imports)}
    report = {"programs": len(rows), "instruction_views": len(tasks),
              "structurally_eligible_programs": sum(r["eligible"] for r in eligibility),
              "reasons": dict(Counter(r["reason"] for r in eligibility)),
              "dataset_revision": CANITEDIT_REVISION, "parquet_sha256": CANITEDIT_SHA256,
              "dataset_url": CANITEDIT_URL,
              "license_note": "Pinned dataset card declares MIT. Current upstream code license is BSD-3-Clause with a no-training restriction. Evaluation only; upstream notice retained separately.",
              "preservation_metric": "unchanged top-level unit AST, a structural proxy; not semantic equivalence",
              "program_details": eligibility}
    write_jsonl(root / "tasks.jsonl", tasks)
    write_json(root / "evaluator.json", oracle)
    write_json(root / "eligibility.json", report)
    return {k: v for k, v in report.items() if k != "program_details"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--canitedit-parquet", type=Path)
    args = parser.parse_args()
    report = {"legacy": export_legacy(args.out),
              "canitedit": import_canitedit(args.out, args.canitedit_parquet),
              "environment": environment()}
    report["file_sha256"] = {str(p.relative_to(args.out)): sha256_file(p)
                              for p in sorted(args.out.rglob("*.json*")) if p.name != "manifest.json"}
    write_json(args.out / "manifest.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("environment", "file_sha256")}, indent=2))


if __name__ == "__main__":
    main()
