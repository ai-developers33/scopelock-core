from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical_json(row) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_identity(root: Path) -> dict:
    # Bind all executable research code and dependency/baseline definitions.
    # Frozen protocols and result/review documents are deliberately outside this
    # set: including a protocol's own source digest would be self-referential.
    paths = {p for directory in ("scopelock", "scripts", "tests")
             for p in (root / directory).rglob("*.py")}
    paths.update((root / "configs").glob("*.lock"))
    paths.update(p for p in (root / "pyproject.toml", root / "configs/published_baselines.json") if p.exists())
    files = {str(p.relative_to(root)): sha256_file(p) for p in sorted(paths)}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"commit": commit, "dirty": dirty, "source_sha256": digest(files), "files": files}


def environment() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "matplotlib", "torch", "transformers", "accelerate",
                 "bitsandbytes", "pyarrow", "python-hcl2", "pandas", "scikit-learn", "z3-solver", "autograd"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}


@dataclass(frozen=True)
class ModelTask:
    """Only model-visible fields. Gold, tests and oracle regions cannot enter this object."""
    task_id: str
    domain: str
    original_source: str
    instruction: str

    @classmethod
    def from_record(cls, row: dict) -> "ModelTask":
        return cls(row["task_id"], row["domain"], row["original_source"], row["instruction"])


def append_record(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(canonical_json(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
