"""Collect real Hugging Face model runs with immutable manifests and complete outputs."""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .common import ModelTask, append_record, code_identity, digest, environment, read_jsonl, sha256_file, write_json
from .editing import METHODS, edit_task
from .sandbox import evaluate_isolated, oracle_runtime


class BudgetError(RuntimeError):
    pass


def select_tasks(tasks, limit, seed):
    """Round-robin domain/edit-type strata with deterministic within-stratum order."""
    if limit is None:
        return tasks
    if limit < 1:
        raise ValueError("The task limit must be positive")
    buckets = defaultdict(list)
    for task in tasks:
        buckets[(task["domain"], task.get("edit_type", task.get("style", "unknown")))].append(task)
    for bucket in buckets.values():
        bucket.sort(key=lambda t: digest({"pilot_seed": seed, "task": t["task_id"]}))
    selected = []
    while len(selected) < limit and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(selected) < limit:
                selected.append(buckets[key].pop(0))
    return selected


def oracle_preflight(timeout=15, python_executable=None):
    result = evaluate_isolated({"fixture": {"kind": "probe"}, "candidate": (
        "import socket, pathlib\n"
        "try:\n    socket.socket()\nexcept PermissionError:\n    pass\n"
        "else:\n    raise AssertionError('network access not denied')\n"
        "assert not pathlib.Path('/content/drive').exists()\n")}, timeout, python_executable=python_executable)
    if not result.get("joint_success"):
        raise RuntimeError("Oracle isolation preflight failed: " + str(result))
    return result


class HFBackend:
    def __init__(self, model_config: dict, config: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.config = torch, config
        if config["device"] == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU unavailable; no CPU substitution for GPU experiments")
        for field in ("revision", "tokenizer_revision"):
            if not re.fullmatch("[0-9a-f]{40}", model_config[field]):
                raise ValueError("Immutable 40-character model/tokenizer revisions are required")
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model_config["id"], revision=model_config["tokenizer_revision"],
                                                       trust_remote_code=False)
        kwargs = {"revision": model_config["revision"], "trust_remote_code": False,
                  "torch_dtype": torch.float16 if config["device"] == "cuda" else torch.float32}
        if config["quantization"] == "nf4":
            if config["device"] != "cuda":
                raise ValueError("This protocol validates NF4 on CUDA only")
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
            kwargs["device_map"] = {"": 0}
        self.model = AutoModelForCausalLM.from_pretrained(model_config["id"], **kwargs)
        if config["quantization"] != "nf4":
            self.model.to(config["device"])
        self.model.eval()
        resolved = getattr(self.model.config, "_commit_hash", None)
        if resolved and resolved != model_config["revision"]:
            raise RuntimeError("Loaded model revision differs from requested revision")
        self.load_seconds = time.perf_counter() - started
        self.calls, self.used_tokens = [], 0
        self.hardware = {"device": config["device"], "cuda": torch.version.cuda,
                         "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                         "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
                         "resolved_model_revision": resolved, "requested_model_revision": model_config["revision"]}

    def sync(self):
        if self.config["device"] == "cuda":
            self.torch.cuda.synchronize()

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def start_task(self, seed):
        import numpy as np
        self.calls, self.used_tokens = [], 0
        random.seed(seed); np.random.seed(seed); self.torch.manual_seed(seed)
        if self.config["device"] == "cuda":
            self.torch.cuda.manual_seed_all(seed)
            self.sync(); self.torch.cuda.reset_peak_memory_stats()

    def memory(self):
        if self.config["device"] != "cuda":
            return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
        return {"peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": self.torch.cuda.max_memory_reserved()}

    def generate(self, prompt, max_tokens, purpose, prompt_lookup=False):
        call = {"purpose": purpose, "prompt": prompt, "requested_max_new_tokens": max_tokens,
                "prompt_lookup_requested": prompt_lookup, "fallback_used": False, "status": "started"}
        self.calls.append(call)
        t0 = time.perf_counter()
        try:
            remaining = self.config["max_total_new_tokens"] - self.used_tokens
            if remaining <= 0:
                raise BudgetError("Aggregate generation budget exhausted")
            cap = min(max_tokens, remaining)
            call["max_new_tokens"] = cap
            messages = [{"role": "user", "content": prompt}]
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            n_input = int(inputs["input_ids"].shape[1])
            call.update({"messages": messages, "rendered_prompt": rendered, "input_tokens": n_input})
            if n_input + cap > self.config["max_context_tokens"]:
                raise BudgetError("Context budget would truncate input or output; task recorded as failed")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            call["tokenize_seconds"] = time.perf_counter() - t0
            kwargs = {"max_new_tokens": cap, "do_sample": self.config["do_sample"], "use_cache": True,
                      "pad_token_id": self.tokenizer.eos_token_id}
            if self.config["do_sample"]:
                kwargs.update(temperature=self.config["temperature"], top_p=self.config["top_p"])
            if prompt_lookup:
                if self.config["do_sample"]:
                    raise ValueError("Prompt lookup comparator is restricted to greedy decoding in this protocol")
                kwargs["prompt_lookup_num_tokens"] = self.config["prompt_lookup_tokens"]
            self.sync(); generation_started = time.perf_counter()
            with self.torch.inference_mode():
                generated = self.model.generate(**inputs, **kwargs)
            self.sync()
            call["generation_seconds"] = time.perf_counter() - generation_started
            ids = generated[0, n_input:]
            n_output = int(ids.shape[0]); self.used_tokens += n_output
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            call.update({"status": "ok", "output_tokens": n_output, "raw_output": text,
                         "output_token_ids": ids.tolist(), "stopped_at_cap": n_output >= cap,
                         "prompt_lookup_applied": prompt_lookup})
            return text
        except BaseException as exc:
            call.update({"status": "error", "exception_type": type(exc).__name__, "error": str(exc)})
            raise
        finally:
            call["wall_seconds"] = time.perf_counter() - t0


def collect(args):
    config = json.loads(args.config.read_text())
    model = next(m for m in config["models"] if m["name"] == args.model)
    if args.split == "test" and not config.get("protocol_frozen"):
        raise ValueError("Freeze and review the protocol before collecting held-out model results")
    tasks = [t for t in read_jsonl(args.data / "tasks.jsonl") if t["split"] == args.split and t["eligible"]]
    tasks = select_tasks(tasks, args.limit, config["order_seed"])
    fixtures = json.loads((args.data / "evaluator.json").read_text())
    if not tasks:
        raise ValueError("No eligible tasks selected")
    methods = config["methods"]
    if any(m not in METHODS for m in methods):
        raise ValueError("Unknown or unimplemented comparator; never silently substitute a baseline")
    if not config["do_sample"] and len(config["seeds"]) != 1:
        raise ValueError("Use one accuracy seed for greedy decoding; timing repeats belong in a separate protocol")
    jobs = [(t, m, s) for t in tasks for m in methods for s in config["seeds"]]
    random.Random(config["order_seed"]).shuffle(jobs)
    root = Path(__file__).resolve().parents[2]
    identity = {"config": config, "selected_model": model, "split": args.split, "limit": args.limit,
                "task_ids": [t["task_id"] for t in tasks], "sampling": "domain_edit_type_round_robin_sha256",
                "source": code_identity(root),
                "tasks_sha256": sha256_file(args.data / "tasks.jsonl"),
                "evaluator_sha256": sha256_file(args.data / "evaluator.json"), "environment": environment(),
                "oracle_environment": oracle_runtime(args.oracle_python)}
    # Dirty flag changes on artifact writes, but code bytes identify what is executed.
    identity["source"].pop("dirty", None)
    run_hash = digest(identity)
    out = args.out / (model["name"] + "_" + run_hash[:16])
    if args.plan_only:
        print(json.dumps({"run_hash": run_hash, "out": str(out), "task_views": len(tasks),
                          "program_groups": len({t['group_id'] for t in tasks}), "expected_records": len(jobs),
                          "methods": methods, "model": model}, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous["run_hash"] != run_hash or previous["identity"] != identity:
            raise RuntimeError("Resume identity mismatch")
    else:
        write_json(manifest_path, {"run_hash": run_hash, "identity": identity, "expected_records": len(jobs),
                                   "status": "prepared", "evidence_kind": "live_model_inference"})
    records_path = out / "records.jsonl"
    old = read_jsonl(records_path) if records_path.exists() else []
    keys = [(r["task_id"], r["method"], r["seed"]) for r in old]
    if len(set(keys)) != len(keys) or any(r["run_hash"] != run_hash for r in old):
        raise RuntimeError("Duplicate or incompatible resume records")
    expected = {(t["task_id"], m, s) for t, m, s in jobs}
    if not set(keys) <= expected:
        raise RuntimeError("Unexpected task/method/seed in resume records")
    write_json(out / "oracle_preflight.json", oracle_preflight(python_executable=args.oracle_python))
    (out / "environment.lock").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True))
    (out / "oracle_environment.lock").write_text(subprocess.check_output(
        [identity["oracle_environment"]["executable"], "-m", "pip", "freeze"], text=True))
    backend = HFBackend(model, config)
    write_json(out / "hardware.json", {**backend.hardware, "model_load_seconds": backend.load_seconds})
    backend.start_task(config["seeds"][0])
    backend.generate("Write a Python function that returns its input. Return code only.", 32, "warmup")
    write_json(out / "warmup.json", {"calls": backend.calls, "excluded_from_task_metrics": True})
    completed = set(keys)
    for task, method, seed in jobs:
        key = task["task_id"], method, seed
        if key in completed:
            continue
        backend.start_task(seed)
        start = time.perf_counter()
        result = {"run_hash": run_hash, "task_id": task["task_id"], "group_id": task["group_id"],
                  "dataset": task["dataset"], "domain": task["domain"], "style": task.get("style"),
                  "model": model, "method": method, "seed": seed,
                  "original_source": task["original_source"], "instruction": task["instruction"],
                  "evidence_kind": "live_model_inference", "status": "started"}
        try:
            edited = edit_task(ModelTask.from_record(task), method, backend, config)
            result.update(edited)
            fixture = {k: v for k, v in fixtures[task["oracle_ref"]].items()
                       if k not in ("gold_source", "collateral_mutations")}
            result["oracle"] = evaluate_isolated({"candidate": edited["candidate"], "fixture": fixture},
                                                  config["oracle_timeout_seconds"], python_executable=args.oracle_python)
            result["status"] = "completed" if result["oracle"]["status"] == "ok" else "oracle_error"
        except Exception as exc:
            result.update(status="failed", exception_type=type(exc).__name__, error=str(exc),
                          oracle={"joint_success": False, "target_pass": False, "valid": False,
                                  "preservation_pass": None, "status": "generation_failed"})
            if backend.config["device"] == "cuda":
                backend.torch.cuda.empty_cache()
        result.update({"end_to_end_seconds": time.perf_counter() - start, "calls": backend.calls,
                       "input_tokens": sum(c.get("input_tokens", 0) for c in backend.calls),
                       "output_tokens": sum(c.get("output_tokens", 0) for c in backend.calls), **backend.memory()})
        selected = set(result.get("selected_units", []))
        required = set(fixtures[task["oracle_ref"]].get("gold_units", []))
        global_method = method in ("Full-Regen", "Prompt-Fence", "Prompt-Lookup", "Unified-Diff-Patch")
        result["region_diagnostics"] = {"required_unit_recall": len(selected & required) / len(required) if required and not global_method else None,
                                        "extra_selected_units": len(selected - required) if not global_method else None,
                                        "diagnostic_gold_access_after_generation_only": True}
        append_record(records_path, result)
        completed.add(key)
        print(f"{len(completed)}/{len(jobs)} {task['task_id']} {method}: {result['status']} joint={result['oracle'].get('joint_success')}", flush=True)
    manifest = json.loads(manifest_path.read_text())
    manifest.update(status="complete" if completed == expected else "incomplete", completed_records=len(completed))
    write_json(manifest_path, manifest)
    print("Run output:", out.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/live_pilot.json"))
    p.add_argument("--data", type=Path, default=Path("data/legacy"))
    p.add_argument("--model", required=True)
    p.add_argument("--split", choices=["development", "test"], default="development")
    p.add_argument("--out", type=Path, default=Path("results/live"))
    p.add_argument("--limit", type=int)
    p.add_argument("--oracle-python", help="Trusted CPU-only test interpreter; defaults to this process's Python")
    p.add_argument("--plan-only", action="store_true")
    collect(p.parse_args())


if __name__ == "__main__":
    main()
