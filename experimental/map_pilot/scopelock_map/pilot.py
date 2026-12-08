"""Reviewed GPU generation collector. Never executes generated or benchmark code."""
from __future__ import annotations

import argparse
import ast
import gc
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

from .protocol import (canonical, digest, file_sha256, record_key, source_identity,
                       validate_frozen, validate_records, write_json)


def environment_snapshot():
    # Only explicit public machine/software fields; never collect environment
    # variables, account credentials or the contents of unrelated files.
    packages = dict(sorted((d.metadata["Name"].lower(), d.version)
                           for d in importlib.metadata.distributions() if d.metadata.get("Name")))
    result = {"python": platform.python_version(), "platform": platform.platform(), "packages": packages}
    try:
        import torch
        result["torch"] = torch.__version__
        result["cuda_runtime"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        result["gpus"] = [{"name": torch.cuda.get_device_properties(i).name,
                           "total_memory": torch.cuda.get_device_properties(i).total_memory,
                           "capability": list(torch.cuda.get_device_capability(i))}
                          for i in range(torch.cuda.device_count())]
    except ImportError:
        result["cuda_available"] = False
        result["gpus"] = []
    return result


def validate_direct_pins(root, environment):
    for line in Path(root, "requirements.lock").read_text().splitlines():
        if not line or line.lstrip().startswith("#"):
            continue
        name, wanted = line.split("==")
        actual = environment["packages"].get(name.lower())
        if not actual or actual.split("+", 1)[0] != wanted:
            raise ValueError(f"Dependency mismatch: {name} requires {wanted}, observed {actual}")


def compiler_preflight(timeout=30):
    from .compiler_oracle import run_pyright_diagnostics
    good = run_pyright_diagnostics("def f(x: int) -> int:\n    return x + 1\n", timeout_sec=timeout)
    bad = run_pyright_diagnostics("def f(x: int) -> int:\n    return missing_name\n", timeout_sec=timeout)
    if good.status != "PASS" or bad.status != "VIOLATED" or not bad.diagnostics:
        raise RuntimeError("Pyright known-good/known-bad controls failed; no GPU inference permitted")
    from dataclasses import asdict
    return {"good": asdict(good), "bad": asdict(bad)}


def load_inputs(root):
    from .real_benchmarks import load_generation_tasks
    root = Path(root)
    template = json.loads((root / "protocols/pilot_template.json").read_text())
    manifest_path = root / "protocols/public_data_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if template["data_manifest_sha256"] != file_sha256(manifest_path):
        raise ValueError("Dataset manifest changed after protocol design")
    tasks = load_generation_tasks(root / "data/generation_tasks.jsonl", manifest)
    review_path = root / "review/independent_review.json"
    review = json.loads(review_path.read_text())
    protocol = json.loads((root / "protocols/pilot_frozen.json").read_text())
    validate_frozen(protocol, template, tasks, review, source_identity(root), file_sha256(review_path))
    return protocol, tasks


def read_records(path, protocol):
    path = Path(path)
    rows = []
    if path.exists():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line:
                raise ValueError(f"Empty record line {number}; no silent repair")
            rows.append(json.loads(line))
    validate_records(rows, protocol)
    for row in rows:
        relative = Path(row["artifact_file"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] != ("artifacts",):
            raise ValueError("Unsafe artifact path")
        artifact = path.parent / relative
        if (any(p.is_symlink() for p in [artifact, *artifact.parents] if p != path.parent.parent)
                or not artifact.resolve().is_relative_to(path.parent.resolve())
                or not artifact.is_file() or file_sha256(artifact) != row["artifact_sha256"]):
            raise ValueError("Raw artifact is missing or has changed")
        raw = json.loads(artifact.read_text())
        identity = raw.get("identity", {})
        if not identity or any(row.get(k) != v for k, v in identity.items()):
            raise ValueError("Raw artifact identity contradicts summary")
        if set(identity) != set(row_base(protocol, {**row}, row["method"], row["execution_id"])):
            raise ValueError("Raw artifact is missing identity fields")
        trace = raw.get("trace", {})
        if raw.get("evidence_kind") != row["evidence_kind"] or trace.get("status") != row["status"] or trace.get("accepted") != row["accepted"]:
            raise ValueError("Raw termination outcome contradicts summary")
        candidate = trace.get("edited_source")
        if row["candidate_sha256"] != (None if candidate is None else digest(candidate)):
            raise ValueError("Raw candidate contradicts summary digest")
        task = {k: row[k] for k in ("task_id", "benchmark", "dataset", "group_id")}
        task.update(domain="python", split="development", original_source=raw.get("original_source"), instruction=raw.get("instruction"))
        if digest(task) != row["task_sha256"]:
            raise ValueError("Raw original/instruction differs from the pinned task")
        if any(row.get(k) != v for k, v in trace_metrics(trace).items()):
            raise ValueError("Raw trace metrics contradict the record summary")
    return rows


def trace_metrics(trace):
    """Recompute summary counts from retained calls, without executing candidates."""
    calls = trace.get("calls", [])
    observed, mask_count, generation_inputs = 0, 0, 0
    unknown = trace.get("status") in {"interrupted", "failed"} and not calls
    for call in calls:
        value = call.get("output_tokens")
        ids = call.get("output_token_ids")
        if value is not None:
            if type(value) is not int or value < 0 or not isinstance(ids, list) or len(ids) != value:
                raise ValueError("Output token count differs from raw token IDs")
            if any(type(i) is not int or i < 0 for i in ids):
                raise ValueError("Invalid raw token ID")
            observed += value
        elif call.get("budget_accounting") == "conservative_full_cap_after_generation_exception":
            unknown = True
        for key, amount in (("mask_invocations", call.get("decoding", {}).get("mask_invocations", 0)),
                            ("input_tokens", call.get("input_tokens", 0))):
            if type(amount) is not int or amount < 0:
                raise ValueError("Invalid trace counter: " + key)
            if key == "mask_invocations": mask_count += amount
            else: generation_inputs += amount
    localization = trace.get("localization") or {}
    localization_inputs = localization.get("total_input_tokens", 0)
    if type(localization_inputs) is not int or localization_inputs < 0:
        raise ValueError("Invalid localization input-token count")
    candidate = trace.get("edited_source")
    syntax = None
    if candidate is not None and trace.get("status") not in {"failed", "timeout", "interrupted"}:
        if not isinstance(candidate, str): raise ValueError("Candidate is not source text")
        try:
            compile(ast.parse(candidate), "<candidate-never-executed>", "exec")
            syntax = True
        except (SyntaxError, ValueError): syntax = False
        except (MemoryError, RecursionError): pass
    lost_trace = trace.get("status") in {"interrupted", "failed"} and not calls
    return {"generated_tokens": None if unknown else observed,
            "prompt_tokens": None if lost_trace else generation_inputs + localization_inputs,
            "generation_input_tokens": None if lost_trace else generation_inputs,
            "localizer_input_tokens": None if lost_trace else localization_inputs,
            "mask_invocations": None if lost_trace else mask_count, "syntax_valid": syntax,
            "active_units_count": len(trace.get("active_units", [])), "total_units": trace.get("total_units")}


def row_base(protocol, task, method, execution_id):
    return {"run_id": protocol["run_id"], "protocol_sha256": protocol["protocol_sha256"],
            "execution_id": execution_id, "source_sha256": protocol["source_sha256"],
            "task_id": task["task_id"], "task_sha256": task["task_sha256"], "group_id": task["group_id"],
            "dataset": task["dataset"], "benchmark": task["benchmark"], "method": method,
            "model_id": protocol["model"]["id"], "model_revision": protocol["model"]["revision"],
            "tokenizer_revision": protocol["model"]["tokenizer_revision"],
            "functional_status": "NOT_RUN_REQUIRES_SANDBOX", "functional_success": None,
            "semantic_verification": "UNKNOWN", "minimality_certification": "NOT_CLAIMED",
            "seed": protocol["seed"], "phase": protocol["phase"]}


def run_grid(engine, tasks, protocol, output, execution_id, *, evidence_kind, source_guard=None):
    """Persist raw attempts and exactly one terminal record per planned cell.

    A started cell left by a killed process becomes INTERRUPTED on resume; it
    is never silently rerun with an extra generation opportunity.
    """
    if evidence_kind not in {"live_model_generation", "unit_control"}:
        raise ValueError("Explicit evidence kind required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "records.jsonl"
    records = read_records(path, protocol)
    if any(r.get("execution_id") != execution_id or r.get("evidence_kind") != evidence_kind for r in records):
        raise ValueError("Cannot mix execution environments or test controls with live evidence")
    completed = {record_key(r) for r in records}
    for task in tasks:
        for method in protocol["method_order_by_task"][task["task_id"]]:
            base = row_base(protocol, task, method, execution_id)
            key = record_key(base)
            if key in completed:
                continue
            if source_guard is not None:
                source_guard()
            name = digest(list(key))[:32]
            started_path = output / "pending" / (name + ".json")
            raw_path = output / "artifacts" / (name + ".json")
            begin = time.perf_counter()
            if started_path.exists():
                pending = json.loads(started_path.read_text())
                if pending != dict(base, evidence_kind=evidence_kind):
                    raise ValueError("Pending attempt identity mismatch")
                trace = {"status": "interrupted", "accepted": False, "edited_source": None,
                         "reason": "Previous process ended before recording a terminal outcome; no automatic retry",
                         "calls": [], "generation_tokens_exact": None}
                # Preserve any artifact written before interruption instead of replacing it.
                if raw_path.exists():
                    trace["previous_partial_artifact"] = json.loads(raw_path.read_text())
            else:
                write_json(started_path, dict(base, evidence_kind=evidence_kind))
                try:
                    trace = engine.run_method(orig_source=task["original_source"], instruction=task["instruction"],
                                              domain=task["domain"], method_name=method,
                                              lambda_penalty=protocol["lambda_penalty"])
                    if not isinstance(trace, dict):
                        raise TypeError("Engine returned no machine-readable trace")
                except Exception as exc:
                    # Candidate/model errors are terminal observations, not exclusions.
                    trace = {"status": "failed", "accepted": False, "edited_source": None,
                             "error_type": type(exc).__name__, "reason": str(exc), "calls": [],
                             "generation_tokens_exact": None}
            if trace.get("status") not in {"completed", "abstained", "invalid", "timeout", "failed", "interrupted"}:
                trace = {"status": "failed", "accepted": False, "edited_source": None,
                         "reason": "Unrecognized engine termination status", "unrecognized_trace": trace, "calls": []}
            if type(trace.get("accepted")) is not bool:
                raise ValueError("Engine acceptance must be an explicit Boolean")
            metrics = trace_metrics(trace)
            raw = {"identity": base, "evidence_kind": evidence_kind,
                   "original_source": task["original_source"], "instruction": task["instruction"], "trace": trace}
            write_json(raw_path, raw)
            candidate = trace.get("edited_source")
            row = dict(base, evidence_kind=evidence_kind, status=trace["status"],
                       accepted=trace["accepted"],
                       artifact_file=raw_path.relative_to(output).as_posix(), artifact_sha256=file_sha256(raw_path),
                       candidate_sha256=None if candidate is None else digest(candidate),
                       end_to_end_seconds=time.perf_counter() - begin, **metrics)
            if source_guard is not None:
                source_guard()
            validate_records([*records, row], protocol)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(canonical(row) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            started_path.unlink()
            records.append(row)
            completed.add(key)
            print(f"{len(records)}/{len(tasks)*len(protocol['methods'])}: {task['task_id']} {method} {row['status']}", flush=True)
    validate_records(records, protocol, complete=True)
    return records


def run_pilot(root, results_root):
    root = Path(root).resolve()
    protocol, tasks = load_inputs(root)
    env = environment_snapshot()
    validate_direct_pins(root, env)
    if not env["cuda_available"]:
        raise RuntimeError("CUDA GPU unavailable; inference has not started")
    controls = compiler_preflight(protocol["budgets"]["compiler_timeout_seconds"])
    execution_id = digest({"protocol": protocol["protocol_sha256"], "environment": env})
    out = Path(results_root).resolve() / execution_id[:24]
    out.mkdir(parents=True, exist_ok=True)
    env_path = out / "environment.json"
    if env_path.exists() and json.loads(env_path.read_text()) != env:
        raise ValueError("Existing output environment differs")
    write_json(env_path, env)
    write_json(out / "protocol.json", protocol)
    write_json(out / "compiler_controls.json", controls)
    (out / "environment.lock").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from huggingface_hub import snapshot_download
    from .decoding_methods import MAPCodeEditingEngine
    from .real_benchmarks import analyze_pilot
    random.seed(protocol["seed"]); np.random.seed(protocol["seed"]); torch.manual_seed(protocol["seed"])
    torch.cuda.manual_seed_all(protocol["seed"])
    model = tokenizer = engine = None
    cfg = protocol["model"]
    def source_guard():
        if source_identity(root)["source_sha256"] != protocol["source_sha256"]:
            raise ValueError("Executable source changed after review; stop and freeze a new pilot")
    try:
        tokenizer_snapshot = Path(snapshot_download(cfg["id"], revision=cfg["tokenizer_revision"],
            allow_patterns=["config.json", "tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"]))
        if tokenizer_snapshot.name != cfg["tokenizer_revision"]:
            raise RuntimeError("Tokenizer snapshot directory does not match the immutable revision")
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_snapshot), local_files_only=True, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["id"], revision=cfg["revision"], trust_remote_code=False, device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
        model.eval()
        resolved = {"model_revision": getattr(model.config, "_commit_hash", None),
                    "tokenizer_revision": tokenizer_snapshot.name,
                    "tokenizer_files": {p.name: file_sha256(p) for p in sorted(tokenizer_snapshot.iterdir())
                                        if p.is_file() and (p.name.startswith("tokenizer") or p.name in {
                                            "config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"})}}
        if resolved["model_revision"] != cfg["revision"] or resolved["tokenizer_revision"] != cfg["tokenizer_revision"]:
            raise RuntimeError("Resolved model/tokenizer commits differ or cannot be established")
        write_json(out / "model_identity.json", resolved)
        source_guard()
        engine = MAPCodeEditingEngine(model, tokenizer, cfg["id"], config=protocol["budgets"])
        rows = run_grid(engine, tasks, protocol, out, execution_id, evidence_kind="live_model_generation", source_guard=source_guard)
        write_json(out / "generation_summary.json", analyze_pilot(rows, protocol))
        write_json(out / "completion.json", {"status": "COMPLETE_GENERATION_PILOT", "records": len(rows),
                                            "functional_evaluation": "NOT_RUN_REQUIRES_SANDBOX",
                                            "main_campaign_enabled": False})
        return out
    except Exception as exc:
        write_json(out / "run_failure.json", {"status": "RUN_INCOMPLETE", "type": type(exc).__name__, "error": str(exc)})
        raise
    finally:
        # One owner per model; no retained 7B aliases or cross-model globals.
        del engine, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("generation_results"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        protocol, tasks = load_inputs(args.root)
        print(canonical({"status": "FROZEN_INPUTS_VALID", "tasks": len(tasks), "run_id": protocol["run_id"]}))
    else:
        print(run_pilot(args.root, args.output))


if __name__ == "__main__":
    main()
