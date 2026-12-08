"""Content-bound review and resume gates for a development generation pilot."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

METHODS = ("full_regeneration", "preservation_prompt", "schema_full", "likelihood_localized")
PHASE = "development_generation_pilot"
TERMINAL = {"completed", "abstained", "invalid", "timeout", "failed", "interrupted"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_identity(root):
    """Hash code, checks and direct dependency pins; exclude generated evidence."""
    root = Path(root)
    files = []
    for folder in ("scopelock_map", "scripts", "tests"):
        files.extend(root.joinpath(folder).rglob("*.py"))
    files.append(root / "requirements.lock")
    if not files or any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Missing or symlinked executable source")
    inventory = {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(files)}
    return {"source_sha256": digest(inventory), "files": inventory}


def validate_template(template, tasks):
    if template.get("phase") != PHASE or template.get("main_campaign_enabled") is not False:
        raise ValueError("Only a development generation pilot is implemented")
    if template.get("methods") != list(METHODS):
        raise ValueError("Methods differ from the reviewed four-arm pilot")
    if template.get("functional_evaluation") != "NOT_RUN_REQUIRES_SANDBOX":
        raise ValueError("The Colab coordinator must never execute candidate code")
    if template.get("do_sample") is not False or template.get("seed") != 0:
        raise ValueError("This pilot is one greedy run, not repeated accuracy samples")
    if template.get("device") != "cuda":
        raise ValueError("A GPU is required; CPU inference is not a substitute")
    model = template.get("model", {})
    if not model.get("id") or any(not re.fullmatch(r"[0-9a-f]{40}", str(model.get(k, "")))
                                  for k in ("revision", "tokenizer_revision")):
        raise ValueError("Immutable model and tokenizer revisions are required")
    if model.get("trust_remote_code") is not False or model.get("quantization") != "nf4_double_fp16":
        raise ValueError("Unexpected model execution or quantization policy")
    if len(tasks) != 6 or len({t["task_id"] for t in tasks}) != 6 or len({t["group_id"] for t in tasks}) != 6:
        raise ValueError("Pilot requires six distinct development input groups")
    for t in tasks:
        if t.get("split") != "development" or t.get("domain") != "python":
            raise ValueError("Pilot accepts Python development tasks only")
        if {"gold_after_code", "gold_source", "tests", "test_harness", "canonical_solution"} & set(t):
            raise ValueError("Oracle material must be absent from model-facing task rows")
    if template.get("tasks") != [{k: t[k] for k in ("task_id", "group_id", "dataset", "task_sha256")} for t in tasks]:
        raise ValueError("Frozen task identities do not match the prepared inputs")
    order = template.get("method_order_by_task", {})
    if set(order) != {t["task_id"] for t in tasks} or any(len(v) != 4 or set(v) != set(METHODS) for v in order.values()):
        raise ValueError("An explicit per-task method order is required")
    budgets = template.get("budgets", {})
    for key in ("max_total_new_tokens", "max_new_tokens", "max_context_tokens", "max_generations"):
        if type(budgets.get(key)) is not int or budgets[key] < 1:
            raise ValueError("Invalid integer budget: " + key)
    if budgets["max_generations"] != 1 or budgets["max_total_new_tokens"] != budgets["max_new_tokens"]:
        raise ValueError("Initial pilot requires the same one-call output budget in every arm")
    for key in ("generation_timeout_seconds", "compiler_timeout_seconds"):
        value = budgets.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid finite timeout: " + key)
    value = template.get("lambda_penalty")
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid localization threshold")
    return True


def freeze_protocol(template, tasks, review, source, review_sha256):
    validate_template(template, tasks)
    if review.get("decision") != "PASS_FOR_GENERATION_PILOT" or review.get("blocking_findings"):
        raise ValueError("Independent review has not cleared this limited pilot")
    if review.get("source_sha256") != source["source_sha256"] or review.get("template_sha256") != digest(template):
        raise ValueError("Code or protocol changed after review")
    result = dict(template, frozen=True, review_sha256=review_sha256, source_sha256=source["source_sha256"])
    result["protocol_sha256"] = digest(result)
    result["run_id"] = "map-pilot-" + result["protocol_sha256"][:20]
    return result


def validate_frozen(protocol, template, tasks, review, source, review_sha256):
    expected = freeze_protocol(template, tasks, review, source, review_sha256)
    if protocol != expected:
        raise ValueError("Frozen protocol identity mismatch; freeze a new reviewed protocol")
    return True


def record_key(row):
    return (row["model_id"], row["task_id"], row["method"])


def expected_grid(protocol):
    return {(protocol["model"]["id"], t["task_id"], m) for t in protocol["tasks"] for m in protocol["methods"]}


def validate_records(records, protocol, *, complete=False):
    expected = expected_grid(protocol)
    tasks = {t["task_id"]: t for t in protocol["tasks"]}
    seen = set()
    for row in records:
        key = record_key(row)
        if key in seen or key not in expected:
            raise ValueError("Duplicate or unregistered experiment record")
        seen.add(key)
        if row.get("run_id") != protocol["run_id"] or row.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ValueError("Record is not bound to this protocol")
        if row.get("source_sha256") != protocol["source_sha256"]:
            raise ValueError("Record code identity mismatch")
        if row.get("task_sha256") != tasks[row["task_id"]]["task_sha256"]:
            raise ValueError("Record task identity mismatch")
        if any(row.get(k) != tasks[row["task_id"]][k] for k in ("group_id", "dataset")):
            raise ValueError("Record task grouping mismatch")
        if row.get("seed") != protocol["seed"] or row.get("phase") != protocol["phase"]:
            raise ValueError("Record phase/seed mismatch")
        if row.get("evidence_kind") not in {"live_model_generation", "unit_control"}:
            raise ValueError("Missing evidence category")
        if row.get("model_revision") != protocol["model"]["revision"] or row.get("tokenizer_revision") != protocol["model"]["tokenizer_revision"]:
            raise ValueError("Record model/tokenizer revision mismatch")
        if row.get("status") not in TERMINAL:
            raise ValueError("Nonterminal record")
        if type(row.get("accepted")) is not bool or (row["accepted"] and row["status"] != "completed"):
            raise ValueError("Acceptance contradicts the terminal outcome")
        if row.get("functional_status") != "NOT_RUN_REQUIRES_SANDBOX" or row.get("functional_success") is not None:
            raise ValueError("Generation-only records cannot claim functional success")
    if complete and seen != expected:
        raise ValueError("Incomplete planned grid")
    return seen
