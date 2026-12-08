"""Static provenance utilities. These functions never execute benchmark code."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import urllib.request

DATASET_FILES = {
    "nuprl/CanItEdit": {
        "revision": "3c07f38b1f9385f3214fcea94d4664c79df0d36a",
        "path": "data/test-00000-of-00001.parquet",
        "sha256": "9f78b1a2378b96b24d158a6fe83d69aa18e43a360ae3b7d0891c02f660cc6222",
        "rows": 105,
    },
    "bigcode/humanevalpack": {
        "revision": "9a41762f73a8cb23bb5811b73d5aab164efcf378",
        "path": "python/test-00000-of-00001.parquet",
        "sha256": "ed5f15d789156e21222bfcd556c425a39042355c84ae1e8b058abd6a3d7f8075",
        "rows": 164,
    },
}
SPLIT_RULE = "sha256(scopelock-v2.1-dev-split-v1\\0 + group_id) modulo 5 == 0 gives dev; otherwise eval"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_group_id(source: str, domain: str = "python") -> str:
    """Group identical Python syntax, including differing whitespace, together.

    This is exact syntactic grouping, not a claim of semantic clone removal.
    Synthetic template families must receive a shared explicit family ID.
    """
    canonical = ast.dump(ast.parse(source), include_attributes=False) if domain == "python" else source
    return domain + ":" + sha256_text(canonical)


def split_for_group(group_id: str) -> str:
    digest = sha256_text("scopelock-v2.1-dev-split-v1\0" + group_id)
    return "dev" if int(digest, 16) % 5 == 0 else "eval"


def task_input_sha256(source: str, instruction: str) -> str:
    return sha256_text(json.dumps([source, instruction], ensure_ascii=False, separators=(",", ":")))


def validate_data_bytes(repo_id: str, data: bytes) -> None:
    expected = DATASET_FILES[repo_id]["sha256"]
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch for {repo_id}; no fallback is permitted")


def pinned_dataset_path(repo_id: str, cache_dir: str | Path) -> Path:
    spec = DATASET_FILES[repo_id]
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (repo_id.replace("/", "__") + "__" + spec["revision"] + ".parquet")
    if path.exists():
        validate_data_bytes(repo_id, path.read_bytes())
        return path
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{spec['revision']}/{spec['path']}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    validate_data_bytes(repo_id, data)
    temporary = path.with_suffix(".download")
    temporary.write_bytes(data)
    temporary.replace(path)
    return path


def validate_group_separation(tasks) -> None:
    groups = {}
    ids = set()
    inputs = set()
    for task in tasks:
        if task.task_id in ids:
            raise ValueError(f"Duplicate task ID: {task.task_id}")
        ids.add(task.task_id)
        group = task.metadata.get("group_id")
        fingerprint = task.metadata.get("input_sha256")
        if not group or not fingerprint:
            raise ValueError(f"Missing group/input identity: {task.task_id}")
        if fingerprint in inputs:
            raise ValueError(f"Duplicate model input: {task.task_id}")
        inputs.add(fingerprint)
        if group in groups and groups[group] != task.split:
            raise ValueError(f"Group crosses dev/eval: {group}")
        groups[group] = task.split
