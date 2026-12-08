# Cell 8: Load Pinned Public Benchmarks (CanItEdit + HumanEvalFix) & Compute Immutable EXPERIMENT_CONFIG_SHA256
import hashlib
import json
from scopelock.gpu_baselines_and_runner import (
    DEFAULT_GPU_MODELS,
    PINNED_MODEL_REVISIONS,
    compute_codebase_sha256,
    compute_experiment_config_sha256,
)
from scopelock.public_datasets import (
    EvaluationTask,
    PINNED_DATASET_REVISIONS,
    build_industrial_and_derived_multidomain_suite,
    load_public_canitedit_tasks,
    load_public_humanevalfix_python_tasks,
)

canitedit_tasks = []
try:
    canitedit_tasks = load_public_canitedit_tasks(max_tasks=105)
    print(f"Loaded {len(canitedit_tasks)} executable public tasks from nuprl/CanItEdit.")
except Exception as exc:
    print(f"Warning loading nuprl/CanItEdit: {exc}")

humanevalfix_tasks = []
try:
    humanevalfix_tasks = load_public_humanevalfix_python_tasks(max_tasks=80)
    print(f"Loaded {len(humanevalfix_tasks)} executable public tasks from bigcode/humanevalpack (HumanEvalFix-Python).")
except Exception as exc:
    print(f"Warning loading bigcode/humanevalpack: {exc}")

multidomain_tasks = build_industrial_and_derived_multidomain_suite(n_per_domain=30)
print(f"Built {len(multidomain_tasks)} executable Python/SQLite-CTE/Terraform-HCL derived tasks (`is_derived_benchmark=True`).")

ALL_TASKS: list[EvaluationTask] = canitedit_tasks + humanevalfix_tasks + multidomain_tasks
EVAL_TASKS: list[EvaluationTask] = [t for t in ALL_TASKS if t.split == "eval"]
DEV_TASKS: list[EvaluationTask] = [t for t in ALL_TASKS if t.split == "dev"]

manifest = {
    "schema": "scopelock.dataset_manifest.v2.1",
    "pinned_dataset_revisions": PINNED_DATASET_REVISIONS,
    "pinned_model_revisions": PINNED_MODEL_REVISIONS,
    "codebase_sha256": compute_codebase_sha256(str(BASE_PKG_DIR / "scopelock")),
    "total_unique_tasks": len(ALL_TASKS),
    "dev_split_count": len(DEV_TASKS),
    "eval_split_count": len(EVAL_TASKS),
    "by_dataset": {},
    "task_checksums": [
        {
            "task_id": t.task_id,
            "dataset": t.dataset_name,
            "dataset_revision": t.dataset_revision,
            "domain": t.domain,
            "split": t.split,
            "is_derived": t.is_derived_benchmark,
            "license": t.license_id,
            "provenance": t.provenance_uri,
            "sha256": t.source_sha256,
        }
        for t in ALL_TASKS
    ],
}
for t in ALL_TASKS:
    manifest["by_dataset"][t.dataset_name] = manifest["by_dataset"].get(t.dataset_name, 0) + 1

manifest_json = json.dumps(manifest, indent=2, sort_keys=True)
MANIFEST_SHA256 = hashlib.sha256(manifest_json.encode("utf-8")).hexdigest()
(RESULTS_DIR / "dataset_provenance_manifest.json").write_text(manifest_json, encoding="utf-8")
print(f"Dataset Provenance Manifest SHA-256: {MANIFEST_SHA256}")
print("Breakdown by dataset:", manifest["by_dataset"])
