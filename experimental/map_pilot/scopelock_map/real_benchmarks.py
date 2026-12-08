"""Pinned public-input loading and descriptive analysis for a generation-only pilot.

No candidate execution, public-code execution, or official functional scoring is
implemented here. Test/gold records are separate from model-visible task files.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import random
import re
import statistics
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

from .ast_units import partition_artifact

FUNCTIONAL_NOT_RUN = "NOT_RUN_REQUIRES_SANDBOX"
GENERATION_FIELDS = {"task_id", "benchmark", "dataset", "domain", "split", "group_id",
                     "original_source", "instruction", "task_sha256"}
TERMINAL_STATUSES = {"completed", "failed", "abstained", "timeout", "invalid", "interrupted"}


def canonical_digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def normalized_original(source: str) -> str:
    return source.replace("\r\n", "\n").replace("\r", "\n").rstrip() + "\n"


def original_group_id(source: str, domain: str = "python") -> str:
    return hashlib.sha256((domain + "\0" + normalized_original(source)).encode()).hexdigest()


def functional_evaluation_status() -> dict:
    return {"functional_status": FUNCTIONAL_NOT_RUN, "functional_success": None,
            "reason": "No reviewed isolated execution harness has been run."}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_generation_tasks(path: Path | str, manifest: dict) -> list[dict]:
    """Validate exact generation-only bytes, keys, group identity and task hashes."""
    path = Path(path)
    if manifest.get("manifest_sha256") != canonical_digest({k: v for k, v in manifest.items()
                                                            if k != "manifest_sha256"}):
        raise ValueError("Data manifest digest mismatch")
    if manifest.get("main_campaign_enabled") is not False:
        raise ValueError("This input set is development-only")
    expected = manifest["files"]["generation_tasks.jsonl"]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Generation task file changed")
    rows = _read_jsonl(path)
    seen = set()
    for row in rows:
        if set(row) != GENERATION_FIELDS:
            raise ValueError("Generation task schema differs; gold/tests and arbitrary fields are forbidden")
        if row["task_id"] in seen or row["split"] != "development" or row["domain"] != "python":
            raise ValueError("Duplicate or unsupported pilot task")
        seen.add(row["task_id"])
        if row["group_id"] != original_group_id(row["original_source"], row["domain"]):
            raise ValueError("Program group identity mismatch")
        if row["task_sha256"] != canonical_digest({k: v for k, v in row.items() if k != "task_sha256"}):
            raise ValueError("Task content digest mismatch")
        if manifest["selected_task_sha256"].get(row["task_id"]) != row["task_sha256"]:
            raise ValueError("Task is not selected in this manifest")
    if seen != set(manifest["selected_task_ids"]):
        raise ValueError("Missing or unexpected selected task")
    return rows


def code_tokens(source: str) -> list[str]:
    """Whole-artifact Python tokens, excluding comments and formatting tokens."""
    ignored = {tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL, tokenize.NEWLINE,
               tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}
    return [t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type not in ignored]


def token_distance(first: list[str], second: list[str]) -> int:
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for i, value in enumerate(first, 1):
        current = [i]
        for j, other in enumerate(second, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (value != other)))
        previous = current
    return previous[-1]


def compute_edit_fidelity_metrics(before_code: str, gold_after_code: str,
                                  model_code: str, domain: str = "python") -> dict:
    """A declared structural proxy, not EMNLP replication or semantic drift.

    Uses the full artifact and signed pairwise-max-normalized token excess.
    Invalid candidates have null fidelity, never a best-looking zero mutation.
    No relation to functional correctness is inferred.
    """
    output = {"metric_name": "whole_artifact_token_edit_excess_v1", "domain": domain,
              "reference_relative_excess": None, "original_to_reference_distance": None,
              "original_to_candidate_distance": None, "gold_untouched_units": None,
              "reference_untouched_unit_mutation_rate": None,
              "candidate_parse_status": "UNKNOWN", "structural_correspondence_status": "UNKNOWN",
              "semantic_preservation_status": "UNKNOWN",
              "functional_success": None}
    if domain != "python":
        output["reason"] = "Unsupported metric domain"
        return output
    try:
        before_part = partition_artifact(before_code, domain)
        gold_part = partition_artifact(gold_after_code, domain)
        before_part.require_supported()
        gold_part.require_supported()
        before_tokens, gold_tokens = code_tokens(before_code), code_tokens(gold_after_code)
        untouched = {uid: unit.source_text for uid, unit in before_part.unit_by_id.items()
                     if uid in gold_part.unit_by_id and gold_part.unit_by_id[uid].source_text == unit.source_text}
        output["gold_untouched_units"] = len(untouched)
        reference_distance = token_distance(before_tokens, gold_tokens) / max(1, len(before_tokens), len(gold_tokens))
        output["original_to_reference_distance"] = reference_distance
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError) as exc:
        output["reason"] = "Original/reference cannot be parsed: " + type(exc).__name__
        return output
    try:
        ast.parse(model_code)
        compile(model_code, "<candidate-not-executed>", "exec")
        candidate = partition_artifact(model_code, domain)
        if candidate.status != "PASS":
            output.update(candidate_parse_status="VALID_SYNTAX_ONLY", reason="Unsupported candidate unit correspondence")
            return output
        candidate_tokens = code_tokens(model_code)
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError) as exc:
        output.update(candidate_parse_status="VIOLATED", reason=type(exc).__name__)
        return output
    distance = token_distance(before_tokens, candidate_tokens) / max(1, len(before_tokens), len(candidate_tokens))
    mutation_rate = (sum(uid not in candidate.unit_by_id or candidate.unit_by_id[uid].source_text != original
                         for uid, original in untouched.items()) / len(untouched)) if untouched else None
    output.update(candidate_parse_status="VALID_SYNTAX_ONLY", structural_correspondence_status="AVAILABLE",
                  original_to_candidate_distance=distance,
                  reference_relative_excess=distance - reference_distance,
                  reference_untouched_unit_mutation_rate=mutation_rate)
    return output


def _group_means(values, groups):
    buckets = defaultdict(list)
    for value, group in zip(values, groups):
        buckets[group].append(float(value))
    return [statistics.fmean(buckets[group]) for group in sorted(buckets)]


def clustered_mean(values, groups, *, draws: int = 2000, seed: int = 20261207) -> dict:
    means = _group_means(values, groups)
    result = {"mean": statistics.fmean(means) if means else None,
              "program_groups": len(means), "observations": len(values),
              "weighting": "equal normalized-original-program weight", "ci95": None}
    if len(means) < 10:
        result["interval_status"] = "NOT_ESTIMATED_SMALL_DEVELOPMENT_PILOT"
        return result
    rng = random.Random(seed)
    boot = sorted(statistics.fmean(rng.choices(means, k=len(means))) for _ in range(draws))
    result.update(ci95=[boot[math.floor(.025 * (draws - 1))], boot[math.ceil(.975 * (draws - 1))]],
                  interval_status="PROGRAM_CLUSTER_PERCENTILE_BOOTSTRAP", draws=draws, seed=seed)
    return result


def analyze_pilot(records: list[dict], protocol: dict) -> dict:
    """Reject mixed identities and incomplete grids; summarize generation only.

    There is intentionally no pass@1, functional McNemar test, or main-campaign
    significance claim while the evaluation status remains NOT_RUN.
    """
    if protocol.get("phase") != "development_generation_pilot" or protocol.get("main_campaign_enabled", False):
        raise ValueError("This analyzer accepts only the gated development generation pilot")
    if protocol.get("protocol_sha256") != canonical_digest({k: v for k, v in protocol.items()
                                                            if k not in {"protocol_sha256", "run_id"}}):
        raise ValueError("Protocol content digest mismatch")
    if protocol.get("frozen") is not True or protocol.get("run_id") != "map-pilot-" + protocol["protocol_sha256"][:20]:
        raise ValueError("Protocol is not frozen or its run identity differs")
    for field in ("source_sha256", "data_manifest_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(protocol.get(field, ""))):
            raise ValueError("Missing immutable identity: " + field)
    tasks = {t["task_id"]: t for t in protocol["tasks"]}
    methods = protocol["methods"]
    if len(tasks) != len(protocol["tasks"]) or len(methods) != len(set(methods)):
        raise ValueError("Duplicate protocol tasks or methods")
    if not tasks or not methods:
        raise ValueError("Empty protocol grid")
    model = protocol["model"]
    if not model.get("id") or any(not re.fullmatch(r"[0-9a-f]{40}", str(model.get(k, "")))
                                   for k in ("revision", "tokenizer_revision")):
        raise ValueError("Unpinned protocol model")
    if any(not re.fullmatch(r"[0-9a-f]{64}", str(t.get(k, "")))
           for t in tasks.values() for k in ("task_sha256", "group_id")):
        raise ValueError("Missing task/program group identity")
    from .protocol import validate_records
    try:
        validate_records(records, protocol, complete=True)
    except KeyError as exc:
        raise ValueError("Missing protocol/result identity field") from exc
    expected = {(task, model["id"], method) for task in tasks for method in methods}
    indexed = {}
    for row in records:
        key = (row.get("task_id"), row.get("model_id"), row.get("method"))
        if key not in expected or key in indexed:
            raise ValueError("Unexpected or duplicate result key")
        for field in ("run_id", "protocol_sha256", "source_sha256"):
            if not protocol.get(field) or row.get(field) != protocol[field]:
                raise ValueError("Mixed or missing " + field)
        for field, model_field in (("model_revision", "revision"), ("tokenizer_revision", "tokenizer_revision")):
            if row.get(field) != model[model_field]:
                raise ValueError("Unbound model/tokenizer revision")
        if row.get("task_sha256") != tasks[key[0]]["task_sha256"]:
            raise ValueError("Task identity mismatch")
        if row.get("group_id") != tasks[key[0]]["group_id"]:
            raise ValueError("Program group identity mismatch")
        if row.get("evidence_kind") != "live_model_generation" or row.get("status") not in TERMINAL_STATUSES:
            raise ValueError("Invalid evidence kind or unfinished attempt")
        if row.get("functional_status") != FUNCTIONAL_NOT_RUN or row.get("functional_success") is not None:
            raise ValueError("This generation pilot cannot claim functional success")
        if type(row.get("accepted")) is not bool:
            raise ValueError("Method acceptance must be Boolean")
        if row["accepted"] != (row["status"] == "completed"):
            raise ValueError("Acceptance contradicts terminal status")
        if not isinstance(row.get("execution_id"), str) or not row["execution_id"]:
            raise ValueError("Missing runtime execution identity")
        syntax = row.get("syntax_valid", row.get("metrics", {}).get("syntax_valid"))
        if syntax is not None and type(syntax) is not bool:
            raise ValueError("Syntax outcome must be Boolean or null")
        if row["status"] in {"failed", "timeout", "interrupted"} and syntax is True:
            raise ValueError("A failed/no-output attempt cannot claim an emitted valid artifact")
        indexed[key] = row
    if len({r["execution_id"] for r in records}) > 1:
        raise ValueError("Mixed runtime execution identities")
    if indexed.keys() != expected:
        raise ValueError(f"Incomplete grid: {len(indexed)} of {len(expected)} attempts")
    output = {"schema": "scopelock.map.generation_analysis.v1", "protocol_sha256": protocol["protocol_sha256"],
              "record_count": len(records), "instruction_views": len(tasks),
              "program_groups": len({t["group_id"] for t in tasks.values()}),
              "functional_status": FUNCTIONAL_NOT_RUN, "functional_success": None,
              "pass_at_1": None, "methods": {}, "paired_generation_comparisons": [],
              "interpretation": ["Generation and syntax diagnostics only; no functional correctness results.",
                                 "Failures and absent outputs remain in planned-attempt denominators.",
                                 "Repeated instruction views are clustered by normalized original text.",
                                 "No significance or generalization claim from this small development pilot."]}
    ordered = sorted(tasks)
    outcomes = {}
    for method in methods:
        rows = [indexed[t, model["id"], method] for t in ordered]
        groups = [tasks[t]["group_id"] for t in ordered]
        syntax = [r.get("syntax_valid", r.get("metrics", {}).get("syntax_valid")) for r in rows]
        success = [s is True for s in syntax]
        accepted = [r["accepted"] for r in rows]
        outcomes[method] = accepted
        entry = {"planned_attempts": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
                 "syntax_valid_count": sum(success), "syntax_unknown_count": sum(s is None for s in syntax),
                 "syntax_invalid_count": sum(s is False for s in syntax),
                 "method_accepted_count": sum(accepted),
                 "method_acceptance_rate": clustered_mean(accepted, groups),
                 "syntax_valid_rate": clustered_mean(success, groups) if all(s is not None for s in syntax) else None}
        for name in ("generated_tokens", "prompt_tokens", "end_to_end_seconds"):
            values = [r.get(name) for r in rows]
            available = [i for i, value in enumerate(values)
                         if type(value) in (int, float) and math.isfinite(value) and value >= 0]
            entry[name] = {"measured_attempts": len(available), "missing_attempts": len(rows) - len(available),
                           "descriptive_mean": clustered_mean([values[i] for i in available],
                                                              [groups[i] for i in available])}
        output["methods"][method] = entry
    baseline = protocol.get("baseline", "full_regeneration")
    if baseline not in methods:
        raise ValueError("Baseline missing from protocol")
    groups = [tasks[t]["group_id"] for t in ordered]
    for method in methods:
        if method != baseline:
            delta = [int(x) - int(y) for x, y in zip(outcomes[method], outcomes[baseline])]
            output["paired_generation_comparisons"].append({"method": method, "baseline": baseline,
                "metric": "method_acceptance_not_functional_correctness", "paired_program_mean_difference": clustered_mean(delta, groups),
                "p_value": None, "test_status": "NOT_TESTED_SMALL_DEVELOPMENT_PILOT"})
    return output
