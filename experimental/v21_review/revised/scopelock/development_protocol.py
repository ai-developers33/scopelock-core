"""Fixed development diagnostic for a JSON source-envelope mask.

The generation manifest contains only public instructions and original source.
Six tasks were chosen for oracle calibration and cannot serve as final evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from .dataset_provenance import DATASET_FILES, source_group_id, split_for_group, validate_data_bytes

MODELS = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
    "deepseek-ai/deepseek-coder-6.7b-instruct": "e5d64addd26a6a1db0f9b863abf6ee3141936807",
    "Qwen/Qwen2.5-Coder-3B-Instruct": "488639f1ff808d1d3d0ba301aef8c11461451ec5",
}
TASK_IDS = {"nuprl/CanItEdit": ("2", "89", "91"),
            "bigcode/humanevalpack": ("Python/101", "Python/104", "Python/128")}
# Digests of the entire input record obtained by projecting the pinned Parquet.
# A user-editable manifest cannot substitute a prompt and rehash itself.
INPUT_DIGESTS = {
    ("nuprl/CanItEdit","2"): "5f8bf703d1ba12d2e63af960d0419a039d903c109bf2e4c7383eddba824491af",
    ("nuprl/CanItEdit","89"): "bb5ffafb489fece4dced9c9045f200270e461ef51c72e8cc27f1a07a41f1220b",
    ("nuprl/CanItEdit","91"): "01a582d4c5b971f5b70e708c9a93bd1de9f94656e2f2797f5b5ed5dc6be20a90",
    ("bigcode/humanevalpack","Python/101"): "f46e0a57e9936f698c1852e5b4229b768d9ea9dc4fd47b694b0e571865a8655f",
    ("bigcode/humanevalpack","Python/104"): "dc4217c9c9233f67f09befa26f34a8616395de1aef2439b212e3372de2e1f2b9",
    ("bigcode/humanevalpack","Python/128"): "fb2a838c472fd12a35377254f3f0b4ca629d51b87fc240d01b072c57317fb420",
}
QUANTIZATION = "bitsandbytes NF4, double quantization, float16 compute"
PURPOSE = "development_envelope_diagnostic"
ARMS = ("envelope_unmasked", "envelope_masked")
BUDGET = {"max_input_tokens": 2048, "max_new_tokens": 512, "do_sample": False, "num_beams": 1}
SCHEMA = "scopelock.envelope_development.v1"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def code_digest() -> str:
    module_dir = Path(__file__).resolve().parent
    files = {p.name: sha(p.read_bytes()) for p in sorted(module_dir.glob("*.py"))}
    return sha(canonical(files))


def make_manifest(files: dict[str, Path]) -> dict:
    import pyarrow.parquet as pq
    inputs = []
    for repo_id, ids in TASK_IDS.items():
        path = files[repo_id]
        validate_data_bytes(repo_id, path.read_bytes())
        if repo_id == "nuprl/CanItEdit":
            key = "id"
            columns = [key, "before", "instruction_descriptive"]
        else:
            key = "task_id"
            columns = [key, "import", "declaration", "buggy_solution", "instruction", "entry_point", "docstring"]
        rows = {str(r[key]): r for r in pq.read_table(path, columns=columns).to_pylist()}
        for task_id in ids:
            row = rows[task_id]
            if repo_id == "nuprl/CanItEdit":
                source, instruction = row["before"], row["instruction_descriptive"]
            else:
                imports = row["import"] + "\n\n" if row["import"] else ""
                source = imports + row["declaration"] + row["buggy_solution"]
                instruction = row["instruction"] or f"Fix the bug in {row['entry_point']}.\n{row['docstring']}"
            group = source_group_id(source)
            if split_for_group(group) != "dev" or not instruction.strip():
                raise ValueError(f"Ineligible development example {repo_id} {task_id}")
            inputs.append({"dataset": repo_id, "id": task_id, "group": group, "split": "dev",
                           "source": source, "instruction": instruction})
    manifest = {"schema": SCHEMA, "purpose": PURPOSE, "sources": DATASET_FILES,
                "models": MODELS, "arms": list(ARMS), "budget": BUDGET,
                "quantization": QUANTIZATION,
                "code_sha256": code_digest(), "tasks": inputs}
    manifest["digest"] = sha(canonical(manifest))
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict):
    if set(manifest) != {"arms","budget","code_sha256","digest","models","purpose","quantization","schema","sources","tasks"}:
        raise ValueError("Unknown protocol fields")
    if manifest["quantization"] != QUANTIZATION or manifest["purpose"] != PURPOSE:
        raise ValueError("Unexpected experimental condition")
    expected = (SCHEMA, MODELS, list(ARMS), BUDGET, DATASET_FILES, code_digest())
    if tuple(manifest.get(k) for k in ("schema", "models", "arms", "budget", "sources", "code_sha256")) != expected:
        raise ValueError("Protocol or source revision mismatch")
    if manifest.get("digest") != sha(canonical({k:v for k,v in manifest.items() if k != "digest"})):
        raise ValueError("Manifest digest mismatch")
    expected_ids = {(d, i) for d, ids in TASK_IDS.items() for i in ids}
    tasks = manifest["tasks"]
    if len(tasks) != len(expected_ids) or {(t["dataset"], t["id"]) for t in tasks} != expected_ids:
        raise ValueError("Unexpected development enrollment")
    for task in tasks:
        if set(task) != {"dataset", "id", "group", "split", "source", "instruction"}:
            raise ValueError("Unexpected generation input fields")
        if sha(canonical(task)) != INPUT_DIGESTS[task["dataset"],task["id"]]:
            raise ValueError("Task differs from independently pinned input")
        group = source_group_id(task["source"])
        if task["group"] != group or task["split"] != "dev" or split_for_group(group) != "dev":
            raise ValueError("Development partition mismatch")


def job_key(manifest, model_id, task, arm):
    return sha(canonical([manifest["digest"], model_id, task["dataset"], task["id"], arm]))


def expected_jobs(manifest):
    return {job_key(manifest, model, t, arm): (model, t, arm)
            for model in MODELS for t in manifest["tasks"] for arm in ARMS}
