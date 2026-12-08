#!/usr/bin/env python3
"""Read-only provenance audit: parse literals, request public HTTP metadata.

Never imports, evaluates, or executes the supplied ScopeLock code, downloaded
programs/tests, model weights, or candidate edits. HTTP bodies are evidence only.
"""
from __future__ import annotations

import ast
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "provenance_http"


def literal_assignment(path: Path, name: str):
    tree = ast.parse(path.read_text())
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def fetch(label: str, url: str, expected_sha: str | None = None):
    req = urllib.request.Request(url, headers={"User-Agent": "ScopeLock-independent-provenance-audit/1.0"})
    result = {"label": label, "url": url, "expected_sha": expected_sha}
    try:
        with urllib.request.urlopen(req, timeout=40) as response:
            body = response.read(12 * 1024 * 1024)
            result.update(http_status=response.status,
                          response_headers={key: value for key, value in response.headers.items() if key.lower() in {"content-type", "etag", "x-repo-commit", "last-modified"}})
    except urllib.error.HTTPError as exc:
        body = exc.read(16384)
        result.update(http_status=exc.code)
    except Exception as exc:
        result.update(http_status=None, classification="inaccessible", error=f"{type(exc).__name__}: {exc}")
        return result
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / (label + ".body")
    dest.write_bytes(body)
    result.update(body_sha256=hashlib.sha256(body).hexdigest(), body_bytes=len(body), evidence_file=str(dest.relative_to(ROOT)))
    try:
        parsed = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        parsed = None
    if isinstance(parsed, dict):
        result["response_sha"] = parsed.get("sha")
        result["provider_error"] = parsed.get("error")
        result["card_license"] = parsed.get("cardData", {}).get("license") if isinstance(parsed.get("cardData"), dict) else None
        result["sibling_paths"] = [item.get("rfilename") for item in parsed.get("siblings", []) if isinstance(item, dict)]
    status = result["http_status"]
    if status == 404:
        result["classification"] = "404"
    elif status == 200 and (not expected_sha or result.get("response_sha") == expected_sha):
        result["classification"] = "verified"
    elif status == 200:
        result["classification"] = "revision_mismatch"
    else:
        result["classification"] = "inaccessible"
    return result


def static_observations():
    """Inspect data syntax and integer template periods, never execute programs."""
    findings = [
        {"id": "P01", "severity": "blocking", "source": ["source/scopelock/public_datasets.py:130-158", "cells/09.py:95-110"], "observation": "Dataset/model revision failures trigger mutable default-branch fallbacks; dataset version strings and converted-parquet refs are not immutable source commits. Tokenizer revision may be inferred from the model rather than observed."},
        {"id": "P02", "severity": "blocking", "source": ["cells/09.py:52-68"], "observation": "PILOT draws first four items per dataset/domain from EVAL_TASKS, not DEV_TASKS. Development informed by these outcomes consumes final evaluation tasks."},
        {"id": "P03", "severity": "blocking", "source": ["source/scopelock/public_datasets.py:304-379", "source/scopelock/public_datasets.py:401-462", "source/scopelock/public_datasets.py:466-529", "cells/08.py:44"], "observation": "Synthetic template rows repeat model-visible inputs across the first-five development split and evaluation split; len(ALL_TASKS) is mislabeled unique."},
        {"id": "P04", "severity": "major", "source": ["source/scopelock/public_datasets.py:367-379", "source/scopelock/public_datasets.py:449-455", "source/scopelock/public_datasets.py:518-524"], "observation": "The three generated template families have local scopelock_v2:// provenance. No Spider/BIRD or public Terraform source artifacts are loaded. CC-BY-SA and MPL labels do not establish provenance; these are synthetic development examples."},
        {"id": "P05", "severity": "major", "source": ["source/scopelock/public_datasets.py:203-206"], "observation": "CanItEdit is labeled CC-BY-4.0, while the pinned Hugging Face card declares MIT and current upstream GitHub LICENSE declares BSD-3-Clause with a no-training restriction. The discrepancy must be preserved and resolved, not silently relabeled."},
        {"id": "P06", "severity": "blocking", "source": ["source/scopelock/public_datasets.py:425-438"], "observation": "The SQL rename oracle compares only final result rows on one fixed database; an unchanged query computes the same results and satisfies this check despite not renaming the column. Three threshold variants also do not change selected rows on the fixture. This is a static deduction, not an executed pass rate."},
        {"id": "P07", "severity": "blocking", "source": ["source/scopelock/public_datasets.py:470-480", "source/scopelock/public_datasets.py:500-512"], "observation": "IaC checks custom parsed blocks and text substrings, not terraform validate/provider schemas. aws_security_group ingress_port and top-level cidr_blocks and aws_ecs_service kms_key_id/container_port are not the documented resource schema. No actual Terraform validation was observed."},
        {"id": "P08", "severity": "major", "source": ["source/scopelock/public_datasets.py:185-206", "source/scopelock/public_datasets.py:260-280", "cells/08.py:48-60"], "observation": "Manifest source_sha256 hashes source+instruction, not test/fixture/oracle bytes. Oracle changes can retain identical task digest. No exclusion manifest, reference/unchanged calibration, or group-based split is enforced."},
        {"id": "P09", "severity": "blocking", "source": ["cells/09.py:43-49", "cells/09.py:122-133", "source/scopelock/gpu_baselines_and_runner.py:303-594"], "observation": "No enclosing per-job failure record handles uncaught inference/patch/verifier exceptions. Checkpoint loading silently permits duplicate keys; completed grid coverage is not validated. Failed or missing jobs can disappear from reported denominators."},
        {"id": "P10", "severity": "blocking", "source": ["source/scopelock/stats_analysis.py:85-89", "source/scopelock/stats_analysis.py:150-169", "cells/10.py:15-19"], "observation": "Analysis silently overwrites duplicate model/task/method records, aggregates datasets/models, and tests only intersecting keys without reporting missing pairs. It does not validate config/revision identity, full expected campaign grid, or task-family independence."},
        {"id": "P11", "severity": "major", "source": ["source/scopelock/gpu_baselines_and_runner.py:327-328", "source/scopelock/gpu_baselines_and_runner.py:448-464", "source/scopelock/gpu_baselines_and_runner.py:498-552", "source/scopelock/stats_analysis.py:153-158"], "observation": "Certified success is structurally unavailable to noncertificate baselines. Posthoc protection sets and interface locks depend on each method's selected region, so the stated identical posthoc evaluation does not use a common fixed preservation contract."},
        {"id": "P12", "severity": "major", "source": ["source/scopelock/gpu_baselines_and_runner.py:225-234", "source/scopelock/gpu_baselines_and_runner.py:292-299", "source/scopelock/gpu_baselines_and_runner.py:476-513"], "observation": "Header-probe tokens and prompt token counts are discarded; latency is stopped before final preservation and heldout evaluation; final assembled artifacts are retained, not all raw attempts/prompts. These metrics are not complete inference cost or end-to-end latency."},
        {"id": "P13", "severity": "major", "source": ["source/scopelock/public_datasets.py:621-629"], "observation": "Scalability construction sets task_oracle_passed=True and PASS without running a task-completion oracle; graph/solver timings cannot be interpreted as LLM task successes."},
        {"id": "P14", "severity": "scope", "source": ["cells/08.py:18-35", "source/scopelock/gpu_baselines_and_runner.py:32-54"], "observation": "Configured public modalities are Python only (CanItEdit<=105, HumanEvalFix<=80); 90 additional rows are synthetic Python/SQL/HCL. No CodeEditorBench, SWE-bench Lite, Spider/BIRD-derived task loader or public Terraform corpus is present. Third model is Qwen 3B, a second size of the same Qwen family; published methods are explicitly labeled approximations."},
        {"id": "P15", "severity": "positive", "source": ["source/scopelock/gpu_baselines_and_runner.py:418-426", "source/scopelock/gpu_baselines_and_runner.py:510-513", "source/scopelock/public_datasets.py:244-268"], "observation": "CEGAR receives the pre-delivery callback, not heldout tests. Posthoc heldout callback is called once after syntax validation and no abstention. All 164 pinned HumanEvalPack Python test strings contain a top-level check call (AST inspection); missing check invocation is not a finding."},
    ]
    summaries = {}
    for domain in ["python", "sql", "iac"]:
        keys = defaultdict(list)
        full_keys = set()
        source_keys = set()
        for i in range(30):
            if domain == "python":
                mode = i % 3
                source_key = i % 7
                key = (i % 7, mode, i % 5 if mode == 1 else None)
                full_key = (i % 7, mode, i % 5 if mode in (0, 1) else None)
            elif domain == "sql":
                source_key = i % 5
                key = (i % 5, i % 2)
                full_key = key
            else:
                source_key = i % 6
                key = (i % 6, i % 2)
                full_key = key
            keys[key].append(i)
            source_keys.add(source_key)
            full_keys.add(full_key)
        overlaps = [ids for ids in keys.values() if any(i < 5 for i in ids) and any(i >= 5 for i in ids)]
        summaries[domain] = {"constructed_rows": 30, "dev_rows": 5, "eval_rows": 25,
                             "distinct_original_sources": len(source_keys), "distinct_model_inputs": len(keys),
                             "distinct_input_and_oracle_parameterizations": len(full_keys),
                             "dev_eval_identical_input_groups": len(overlaps), "overlapping_row_indices": overlaps,
                             "evidence_kind": "static parameter-period analysis; no source/gold/candidate executed"}
    data_inspection = {}
    try:
        import pyarrow.parquet as pq
        for name in ["nuprl__CanItEdit", "bigcode__humanevalpack"]:
            path = OUT / ("datasets_" + name + "_parquet.body")
            rows = pq.read_table(path).to_pylist()
            detail = {"observed_provider_rows": len(rows), "download_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "columns": list(rows[0]), "public_program_executions": 0}
            if name.endswith("humanevalpack"):
                missing = []
                for row in rows:
                    tree = ast.parse(row["test"])
                    if not any(isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == "check" for n in tree.body):
                        missing.append(row["task_id"])
                detail["test_strings_without_top_level_check_call"] = missing
            data_inspection[name] = detail
    except ImportError:
        data_inspection["status"] = "NOT_INSPECTED: install pyarrow==19.0.1 to repeat static data parsing"
    return {"findings": findings, "synthetic_static_counts": summaries, "public_data_static_inspection": data_inspection,
            "live_gpu_rows_created_by_this_audit": 0, "public_oracle_runs_by_this_audit": 0}


def main():
    dataset_pins = literal_assignment(ROOT / "source/scopelock/public_datasets.py", "PINNED_DATASET_REVISIONS")
    model_pins = literal_assignment(ROOT / "source/scopelock/gpu_baselines_and_runner.py", "PINNED_MODEL_REVISIONS")
    requests = []
    for kind, pins in [("datasets", dataset_pins), ("models", model_pins)]:
        for repo, sha in pins.items():
            label = kind + "_" + repo.replace("/", "__")
            base = "https://huggingface.co/api/" + kind + "/" + repo
            requests.extend([(label + "_exact", base + "/revision/" + sha, sha), (label + "_default", base, None)])
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        probes = list(pool.map(lambda args: fetch(*args), requests))
    extra = []
    for item in probes:
        if not item["label"].endswith("_default") or item.get("http_status") != 200:
            continue
        sha = item.get("response_sha")
        if not sha:
            continue
        extra.append((item["label"].replace("_default", "_resolved_exact"), item["url"] + "/revision/" + sha, sha))
        path = item["url"].split("/api/", 1)[1]
        raw_base = "https://huggingface.co/" + (path if path.startswith("datasets/") else path.removeprefix("models/")) + "/resolve/" + sha + "/"
        extra.append((item["label"].replace("_default", "_README"), raw_base + "README.md", None))
        if path.startswith("models/"):
            extra.append((item["label"].replace("_default", "_LICENSE"), raw_base + "LICENSE", None))
        else:
            parquet = "python/test-00000-of-00001.parquet" if "humanevalpack" in path else "data/test-00000-of-00001.parquet"
            extra.append((item["label"].replace("_default", "_parquet"), raw_base + parquet, None))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        probes.extend(pool.map(lambda args: fetch(*args), extra))
    report = {
        "schema": "scopelock-v2.1-provenance-audit.v1",
        "audit_time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "execution_scope": "Own static/HTTP probe only; no supplied source imported or executed; no public/reference/candidate program or tests executed; no GPU inference.",
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT / "source").rglob("*.py"))},
        "dataset_pins": dataset_pins,
        "model_pins": model_pins,
        "http_probes": probes,
        "static_audit": static_observations(),
    }
    public_fields = {"label", "http_status", "expected_sha", "response_sha", "body_sha256",
                     "body_bytes", "classification", "card_license", "evidence_file"}
    report["http_probes"] = [{k:r[k] for k in sorted(public_fields) if k in r} for r in probes]
    report["public_metadata_scope"] = "Public status, revision and byte identity only. Redirect and transport metadata are excluded."
    target = ROOT / "results/provenance_audit.json"
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for item in probes:
        print(item["label"], item["classification"], item.get("http_status"), item.get("response_sha"))


if __name__ == "__main__":
    main()
