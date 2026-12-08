"""Prepare, generate and score a development-only decoding diagnostic.

Generation receives no reference code or test callback. Scoring is a later
Linux job and checks the pinned public inputs against the supplied manifest.
"""
from __future__ import annotations

import argparse
import base64
import gc
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from .dataset_provenance import DATASET_FILES, pinned_dataset_path
from .development_protocol import (ARMS, BUDGET, MODELS, canonical, expected_jobs, job_key,
                                  make_manifest, sha, validate_manifest)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(canonical(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def prepare(directory, cache=None):
    def read(cache_dir):
        return make_manifest({name: pinned_dataset_path(name, cache_dir) for name in DATASET_FILES})
    if cache is None:
        with tempfile.TemporaryDirectory() as ephemeral:
            prepared = read(ephemeral)
    else:
        prepared = read(cache)
    path = directory / "development_manifest.json"
    if path.exists() and prepared != json.loads(path.read_text()):
        raise ValueError("Use a new output directory for this revision")
    write_json(path, prepared)
    return prepared


def read_manifest(directory):
    manifest = json.loads((directory / "development_manifest.json").read_text())
    validate_manifest(manifest)
    return manifest


def ledger(directory, manifest):
    expected = expected_jobs(manifest)
    records = {}
    runtime_path = directory / "runtime.json"
    runtime_sha = sha(canonical(json.loads(runtime_path.read_text()))) if runtime_path.is_file() else None
    for path in sorted((directory / "attempts").glob("*.json")):
        row = json.loads(path.read_text())
        digest = row.pop("record_sha256", None)
        key = row["job_key"]
        if (digest != sha(canonical(row)) or path.stem != key or key not in expected or key in records
                or row["manifest_digest"] != manifest["digest"]):
            raise ValueError(f"Inconsistent attempt receipt {path.name}")
        model, task, arm = expected[key]
        if (row["model_id"], row["revision"], row["dataset"], row["task_id"], row["arm"]) != (
                model, MODELS[model], task["dataset"], task["id"], arm):
            raise ValueError(f"Attempt identity mismatch in {path.name}")
        if row.get("group") != task["group"] or row.get("split") != "dev":
            raise ValueError("Attempt split or group mismatch")
        if runtime_sha is None or row.get("runtime_sha256") != runtime_sha:
            raise ValueError("Attempt does not bind the observed runtime")
        evidence = row["evidence"]
        terminal = {"accepted","rejected","unknown","timeout","error","generation_error","model_load_error","interrupted"}
        if evidence.get("status") not in terminal:
            raise ValueError("Unknown terminal outcome")
        if evidence["status"] != "accepted" and evidence.get("source") is not None:
            raise ValueError("Nonaccepted attempt contains a scored artifact")
        if evidence["status"] == "accepted":
            ids = evidence.get("generated_token_ids")
            if not isinstance(ids, list) or not ids or not isinstance(evidence.get("source"), str):
                raise ValueError("Incomplete accepted generation receipt")
            if (len(ids) > BUDGET["max_new_tokens"] or evidence.get("explicit_eos") is not True
                    or not all(type(token) is int and token >= 0 for token in ids)):
                raise ValueError("Invalid completion token trace")
            prompt_ids = evidence.get("prompt_token_ids")
            if not isinstance(prompt_ids,list) or not 0 < len(prompt_ids) <= BUDGET["max_input_tokens"]:
                raise ValueError("Invalid prompt token trace")
            if arm == "envelope_masked" and evidence.get("mask_applications", 0) != len(ids):
                raise ValueError("Missing historical mask observations")
            from .constrained_decoder import parse_source_envelope, validate_python_hole, EditableHole
            data = base64.b64decode(evidence["raw_bytes_base64"], validate=True)
            if sha(data) != evidence.get("raw_bytes_sha256"):
                raise ValueError("Raw output digest mismatch")
            source = parse_source_envelope(data.decode("utf-8",errors="strict"))
            if source != evidence["source"]:
                raise ValueError("Scored source differs from raw output")
            hole = EditableHole(0,(), "python", task["source"], "", whole_artifact=True)
            validate_python_hole(source, hole)
        records[key] = row
    seen_prompts = {}
    for row in records.values():
        ids = row["evidence"].get("prompt_token_ids")
        if ids:
            pair = (row["model_id"],row["dataset"],row["task_id"])
            if seen_prompts.setdefault(pair,ids) != ids:
                raise ValueError("Unmatched prompts across the two decoding arms")
    return records


def save_attempt(directory, row):
    record = dict(row)
    record["record_sha256"] = sha(canonical(record))
    write_json(directory / "attempts" / (record["job_key"] + ".json"), record)


def generate(directory):
    import fcntl
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from .dev_decode import generate_envelope_attempt
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pretrained generation")
    manifest = read_manifest(directory)
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    prop = torch.cuda.get_device_properties(0)
    runtime = {"python": platform.python_version(), "device": prop.name, "device_bytes": prop.total_memory,
               "cuda": torch.version.cuda,
               "pip_freeze": sorted(subprocess.check_output([sys.executable,"-m","pip","freeze"], text=True).splitlines()),
               "packages": {n: metadata.version(n) for n in (
                   "torch","transformers","accelerate","bitsandbytes","xgrammar","huggingface-hub")}}
    # The lock lives on the same local filesystem as the receipt directory.
    # Each attempt is claimed before sampling and committed by atomic rename.
    # An interruption keeps its place in the assigned denominator.
    with (directory / "generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env_path = directory / "runtime.json"
        if env_path.exists() and json.loads(env_path.read_text()) != runtime:
            raise ValueError("Runtime differs from earlier attempts in this directory")
        write_json(env_path, runtime)
        runtime_sha = sha(canonical(runtime))
        recs = ledger(directory, manifest)
        for model_id, rev in MODELS.items():
            work = [(t,a,job_key(manifest,model_id,t,a)) for t in manifest["tasks"] for a in ARMS
                    if job_key(manifest,model_id,t,a) not in recs]
            if not work:
                continue
            model = tok = None
            load_error = None
            try:
                snapshot = Path(snapshot_download(repo_id=model_id, revision=rev,
                    allow_patterns=["*.json","*.model","*.txt","*.tiktoken","*.safetensors"]))
                if snapshot.name != rev:
                    raise RuntimeError("Model snapshot identity differs from the pinned revision")
                tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
                model = AutoModelForCausalLM.from_pretrained(snapshot, quantization_config=config,
                    device_map={"":0}, local_files_only=True, use_safetensors=True, trust_remote_code=False)
                model.eval()
            except (OSError, RuntimeError, ValueError, ImportError) as exc:
                load_error = type(exc).__name__
            for task, arm, key in work:
                started = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                row = {"manifest_digest":manifest["digest"], "job_key":key, "dataset":task["dataset"],
                       "task_id":task["id"], "group":task["group"], "split":"dev", "model_id":model_id,
                       "revision":rev, "arm":arm, "runtime_sha256":runtime_sha}
                if load_error:
                    e = {"status":"model_load_error","error_type":load_error,"source":None}
                else:
                    # A lost GPU session leaves an explicit interrupted pass@1 attempt.
                    # Resuming cannot silently draw a second candidate for this job.
                    save_attempt(directory, dict(row, evidence={"status":"interrupted","source":None}))
                    try:
                        e = generate_envelope_attempt(model, tok, task["source"], task["instruction"],
                              masked=arm=="envelope_masked", max_input_tokens=BUDGET["max_input_tokens"],
                              max_new_tokens=BUDGET["max_new_tokens"])
                        torch.cuda.synchronize()
                    except Exception as exc:
                        # Exceptions are terminal records, never discarded from the assigned denominator.
                        e = {"status":"generation_error","error_type":type(exc).__name__,"source":None}
                row.update(evidence=e, elapsed_s=time.perf_counter()-started,
                           cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
                save_attempt(directory, row)
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
    records = ledger(directory, manifest)
    print(f"{len(records)} terminal development attempts of {len(expected_jobs(manifest))}")


def score(directory, cache):
    import pyarrow.parquet as pq
    from .sandbox_runner import run_sandboxed_python_unit_test
    manifest = read_manifest(directory)
    paths = {name:pinned_dataset_path(name, cache) for name in DATASET_FILES}
    if make_manifest(paths) != manifest:
        raise ValueError("Generation inputs differ from the pinned upstream data")
    records = ledger(directory, manifest)
    expected = expected_jobs(manifest)
    if set(records) != set(expected):
        raise ValueError(f"Scoring requires all assigned jobs: {len(records)} of {len(expected)} received")
    pytests = {}
    for repo_id, path in paths.items():
        can = repo_id == "nuprl/CanItEdit"
        key = "id" if can else "task_id"
        for row in pq.read_table(path, columns=[key, "tests"] if can else [key,"test_setup","test"]).to_pylist():
            oracle = row["tests"] if can else row["test_setup"] + "\n" + row["test"]
            pytests[repo_id,str(row[key])] = oracle
    probe_ok, _ = run_sandboxed_python_unit_test("def f(): return 1","assert f() == 1")
    if not probe_ok:
        raise RuntimeError("Isolated scoring worker unavailable")
    rows = []
    for key, record in records.items():
        model, task, arm = expected[key]
        outcome = record["evidence"]
        oracle = pytests[task["dataset"],task["id"]]
        passed, msg = False, "no accepted candidate"
        if outcome["status"] == "accepted":
            passed, msg = run_sandboxed_python_unit_test(outcome["source"], oracle, 6)
        rows.append({"job_key":key,"model_id":model,"dataset":task["dataset"],"task_id":task["id"],
                     "group":task["group"],"arm":arm,"generation_status":outcome["status"],
                     "oracle_sha256":sha(oracle.encode()),"finite_test_pass":passed,"observation":msg})
    result = {"manifest_digest":manifest["digest"],"assigned":len(expected),"terminal":len(records),
              "tested_development_only":True,"rows":rows}
    write_json(directory / "development_observations.json", result)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare","generate","score","status"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        m = prepare(args.out, args.cache)
        print(f"Prepared {len(m['tasks'])} development tasks and {len(expected_jobs(m))} assigned jobs")
    elif args.action == "generate":
        generate(args.out)
    elif args.action == "score":
        score(args.out, args.cache or args.out / "score_cache")
    else:
        m = read_manifest(args.out)
        print(f"{len(ledger(args.out,m))} terminal jobs of {len(expected_jobs(m))} assigned")


if __name__ == "__main__":
    main()
