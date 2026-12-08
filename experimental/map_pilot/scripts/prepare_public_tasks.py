#!/usr/bin/env python3
"""Prepare six pinned public development inputs without executing any benchmark code.

Download only pinned Parquet/data-card bytes, verify their known SHA-256 values,
then separate model-visible inputs from reference/test records. Main evaluation
and ordinary-subprocess candidate execution are not supported.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scopelock_map.real_benchmarks import (canonical_digest, original_group_id,
                                         normalized_original, FUNCTIONAL_NOT_RUN)

SOURCES = {
    "canitedit": {
        "repo_id": "nuprl/CanItEdit", "revision": "3c07f38b1f9385f3214fcea94d4664c79df0d36a",
        "license": "UNRESOLVED_MIT_CARD_VS_REPOSITORY_RESTRICTION",
        "dataset_card_license": "MIT",
        "upstream_repository_license": {
            "name": "BSD 3-Clause License with Machine Learning Restriction",
            "url": "https://github.com/nuprl/CanItEdit/blob/main/LICENSE",
            "git_blob_sha": "c827601fe9f28f450bc99f425bf950e6b754f48a",
            "copyright": "Copyright (c) 2023--2025 Northeastern University",
            "restriction_summary": "Condition 4 prohibits model training. The upstream repository text differs from the MIT declaration in the pinned Hugging Face dataset card; scope and precedence are unresolved.",
            "preservation": "Retain both provenance declarations and the full upstream license in THIRD_PARTY_NOTICES; do not apply the project license to these data."},
        "pilot_usage": "Training-free generation/evaluation only; no training or fine-tuning. This scope statement does not resolve the licensing discrepancy.",
        "benchmark_rows": 105,
        "files": {
            "data/test-00000-of-00001.parquet": "9f78b1a2378b96b24d158a6fe83d69aa18e43a360ae3b7d0891c02f660cc6222",
            "README.md": "89187da6ae287063cebfdb3b4ec6621fb989a36e482b4d56992dea9923138988"}},
    "humanevalfix": {
        "repo_id": "bigcode/humanevalpack", "revision": "9a41762f73a8cb23bb5811b73d5aab164efcf378",
        "license": "MIT", "dataset_card_license": "MIT", "benchmark_rows": 164,
        "files": {
            "python/test-00000-of-00001.parquet": "ed5f15d789156e21222bfcd556c425a39042355c84ae1e8b058abd6a3d7f8075",
            "README.md": "38c39ae78cf49c548a87082e0317c58681b682b3922d6edbb295abe843342632"}},
}
SELECTED_IDS = ["canitedit_desc_3", "canitedit_desc_89", "canitedit_lazy_90", "canitedit_lazy_91",
                "humanevalfix_Python_0", "humanevalfix_Python_1"]


def write_immutable(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise FileExistsError(f"Refusing to replace different frozen data: {path}")
    path.write_bytes(data)


def asset_path(source: dict, name: str, cache: Path) -> Path:
    return cache / (source["repo_id"].replace("/", "_") + "_" + source["revision"] + "_" + name.replace("/", "_"))


def get_asset(source: dict, name: str, cache: Path, offline: bool) -> Path:
    path = asset_path(source, name, cache)
    if path.exists():
        data = path.read_bytes()
    else:
        if offline:
            raise FileNotFoundError(f"Pinned asset missing from offline cache: {path.name}")
        url = f"https://huggingface.co/datasets/{source['repo_id']}/resolve/{source['revision']}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(2_000_001)
        if len(data) > 2_000_000:
            raise ValueError("Unexpectedly large benchmark asset")
    if hashlib.sha256(data).hexdigest() != source["files"][name]:
        raise ValueError(f"Pinned asset checksum mismatch: {source['repo_id']}/{name}")
    write_immutable(path, data)
    return path


def _generation_row(task_id: str, benchmark: str, dataset: str, source: str, instruction: str) -> dict:
    row = {"task_id": task_id, "benchmark": benchmark, "dataset": dataset, "domain": "python",
           "split": "development", "group_id": original_group_id(source),
           "original_source": source, "instruction": instruction.strip()}
    row["task_sha256"] = canonical_digest(row)
    return row


def build_all_views(can_rows: list[dict], human_rows: list[dict]) -> tuple[list[dict], dict]:
    views, oracles = [], {}
    for item in sorted(can_rows, key=lambda r: int(r["id"])):
        before = normalized_original(item["before"])
        after = normalized_original(item["after"])
        for label, key, benchmark in (("desc", "instruction_descriptive", "CanItEdit-Descriptive"),
                                       ("lazy", "instruction_lazy", "CanItEdit-Lazy")):
            instruction = item[key].strip()
            if not instruction or (label == "lazy" and instruction == item["instruction_descriptive"].strip()):
                continue
            row = _generation_row(f"canitedit_{label}_{item['id']}", benchmark, "nuprl/CanItEdit", before, instruction)
            views.append(row)
            oracle = {"task_id": row["task_id"], "group_id": row["group_id"], "upstream_id": str(item["id"]),
                      "dataset": row["dataset"], "domain": "python", "reference_source": after,
                      "test_harness": item["tests"], "entry_point": None,
                      "harness_kind": "official_test_text_not_official_harness_execution",
                      "functional_status": FUNCTIONAL_NOT_RUN}
            oracle["oracle_sha256"] = canonical_digest(oracle)
            oracles[row["task_id"]] = oracle
    for item in sorted(human_rows, key=lambda r: int(r["task_id"].split("/")[-1])):
        imports = item.get("import", "").strip()
        prefix = (imports + "\n\n" if imports else "") + item["declaration"]
        before = normalized_original(prefix + item["buggy_solution"])
        after = normalized_original(prefix + item["canonical_solution"])
        instruction = item.get("instruction", "").strip()
        if not instruction:
            raise ValueError("Pinned HumanEvalPack row lacks its public instruction")
        row = _generation_row("humanevalfix_" + item["task_id"].replace("/", "_"),
                              "HumanEvalFix-Python-Docs-Adaptation", "bigcode/humanevalpack", before, instruction)
        views.append(row)
        setup = item.get("test_setup", "").strip()
        oracle = {"task_id": row["task_id"], "group_id": row["group_id"], "upstream_id": item["task_id"],
                  "dataset": row["dataset"], "domain": "python", "reference_source": after,
                  "test_harness": (setup + "\n" if setup else "") + item["test"],
                  "entry_point": item["entry_point"],
                  "harness_kind": "official_test_text_not_official_harness_execution",
                  "functional_status": FUNCTIONAL_NOT_RUN}
        oracle["oracle_sha256"] = canonical_digest(oracle)
        oracles[row["task_id"]] = oracle
    if len({v["task_id"] for v in views}) != len(views):
        raise ValueError("Duplicate task identifiers")
    return views, oracles


def _jsonl(rows) -> bytes:
    return ("".join(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)).encode()


def prepare(cache_dir: Path, output_dir: Path, manifest_path: Path, offline: bool = False) -> dict:
    import pyarrow.parquet as pq
    rows, data_cards = {}, {}
    for key, source in SOURCES.items():
        for filename in source["files"]:
            path = get_asset(source, filename, cache_dir, offline)
            if filename.endswith(".parquet"):
                rows[key] = pq.read_table(path).to_pylist()
            else:
                data_cards[key] = path.read_bytes()
        if len(rows[key]) != source["benchmark_rows"]:
            raise ValueError("Pinned benchmark row count mismatch")
    views, oracles = build_all_views(rows["canitedit"], rows["humanevalfix"])
    by_id = {row["task_id"]: row for row in views}
    selected = [by_id[task] for task in SELECTED_IDS]
    selected_groups = {row["group_id"] for row in selected}
    if len(selected_groups) != len(selected):
        raise ValueError("Pilot selected repeated original programs")
    # Compatibility is checked on input only, never selected by gold or execution.
    for row in selected:
        tree = ast.parse(row["original_source"])
        if not all(isinstance(node, (ast.FunctionDef, ast.Import, ast.ImportFrom)) for node in tree.body):
            raise ValueError("Selected pilot input is outside the function-only scope")
        if not 1 <= sum(isinstance(node, ast.FunctionDef) for node in tree.body) <= 4:
            raise ValueError("Unexpected selected function count")
        if len(row["original_source"]) > 1800:
            raise ValueError("Selected input exceeds the compatibility length cap")
    generation_bytes, oracle_bytes = _jsonl(selected), _jsonl([oracles[t] for t in SELECTED_IDS])
    write_immutable(output_dir / "generation_tasks.jsonl", generation_bytes)
    write_immutable(output_dir / "oracles.jsonl", oracle_bytes)
    for key, data in data_cards.items():
        write_immutable(output_dir / "provenance" / (key + "_dataset_card.md"), data)
    assignments = [{"task_id": row["task_id"], "group_id": row["group_id"],
                    "split_reservation": "development" if row["group_id"] in selected_groups else "unassigned_evaluation_pool"}
                   for row in views]
    manifest = {"schema": "scopelock.map.public_data.v1", "main_campaign_enabled": False,
                "functional_status": FUNCTIONAL_NOT_RUN, "datasets": SOURCES,
                "selection": {"kind": "fixed_compatibility_development_selection_before_inference",
                    "description": "Two CanItEdit descriptive, two lazy from different original-program groups, and two HumanEvalFix docs-adaptation views; not a random or representative sample.",
                    "input_requirements": "1-4 top-level functions, optional imports, at most 1800 characters; no execution or gold-dependent filtering",
                    "all_same_input_views_reserved_for_development": True,
                    "evaluation_authorized": False},
                "counts": {"benchmark_rows": len(rows["canitedit"]) + len(rows["humanevalfix"]),
                           "instruction_views": len(views), "normalized_original_groups": len({r["group_id"] for r in views}),
                           "selected_development_views": len(selected), "selected_development_groups": len(selected_groups)},
                "selected_task_ids": SELECTED_IDS, "selected_task_sha256": {r["task_id"]: r["task_sha256"] for r in selected},
                "selected_oracle_sha256": {t: oracles[t]["oracle_sha256"] for t in SELECTED_IDS},
                "reserved_development_group_ids": sorted(selected_groups), "split_assignments": assignments,
                "files": {"generation_tasks.jsonl": {"sha256": hashlib.sha256(generation_bytes).hexdigest(), "bytes": len(generation_bytes)},
                          "oracles.jsonl": {"sha256": hashlib.sha256(oracle_bytes).hexdigest(), "bytes": len(oracle_bytes)}},
                "limitations": ["CanItEdit has conflicting MIT dataset-card and restricted-BSD repository declarations; both are preserved, the discrepancy is unresolved, and this pilot does no training or fine-tuning.",
                                "Official data/test text is reused; no official harness equivalence or functional success is claimed.",
                                "Reference solutions are kept separate and are never passed to the model.",
                                "Normalized original-text identity catches repeated views, not all semantic duplicates.",
                                "All views of the six reserved input groups are excluded from any future final evaluation.",
                                "No candidate execution is permitted by this preparation script."]}
    manifest["manifest_sha256"] = canonical_digest(manifest)
    write_immutable(manifest_path, (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode())
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="External immutable raw-data cache")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--manifest", type=Path, default=ROOT / "protocols/public_data_manifest.json")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = prepare(args.cache_dir, args.output_dir, args.manifest, args.offline)
    print(json.dumps({"counts": result["counts"], "manifest_sha256": result["manifest_sha256"],
                      "functional_status": result["functional_status"]}))


if __name__ == "__main__":
    main()
