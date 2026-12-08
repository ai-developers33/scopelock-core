"""Pinned public-data preparation. Preparing an inventory is not running a benchmark.

Model views are allowlisted. Gold programs, private tests and reference patches
remain in evaluator handles or separate fixtures. Compatibility audits never use
the reference patch to choose an editable unit or repository file.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

from .common import digest, sha256_file, write_json, write_jsonl

MODEL_FIELDS = frozenset({"task_id", "dataset", "domain", "original_source", "instruction",
                          "repository", "base_commit", "public_examples", "database_schema", "db_id"})


def source_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(2**20):
            hasher.update(block)
    return hasher.hexdigest()


def model_view(task: dict) -> dict:
    """Allowlist rather than stripping a few known gold fields."""
    return {key: task[key] for key in sorted(MODEL_FIELDS) if key in task}


def registry(path: Path | None = None) -> dict:
    path = path or Path(__file__).resolve().parents[2] / "research/dataset_registry.json"
    return json.loads(path.read_text())


def source_path(name: str, cache: Path, sources: dict) -> Path:
    item = sources[name]
    suffix = Path(item["path"]).suffix
    return cache / (name + suffix)


def fetch_source(name: str, cache: Path, sources: dict, download=False) -> Path:
    """Fail on any digest mismatch. No floating revision or silent redownload."""
    item = sources[name]
    if not re.fullmatch(r"[0-9a-f]{40}", item["revision"]):
        raise ValueError("Source revision must be an immutable Git commit")
    if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
        raise ValueError("Source must have a pinned SHA-256")
    path = source_path(name, cache, sources)
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Missing {path}; use --download to fetch pinned public bytes")
        if not item["url"].startswith("https://") or item["revision"] not in item["url"]:
            raise ValueError("Download URL must bind its immutable revision")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        try:
            with urllib.request.urlopen(item["url"], timeout=60) as response, tmp.open("wb") as out:
                total = 0
                while block := response.read(2**20):
                    total += len(block)
                    if total > 600 * 2**20:
                        raise ValueError("Public-data artifact exceeds declared 600 MiB download limit")
                    out.write(block)
            if source_sha256(tmp) != item["sha256"]:
                raise ValueError("Downloaded source digest mismatch: " + name)
            tmp.replace(path)
        finally:
            if tmp.exists():
                tmp.unlink()
    if source_sha256(path) != item["sha256"]:
        raise ValueError("Cached source digest mismatch: " + name)
    return path


def remove_outer_fence(source: str) -> str:
    lines = source.strip().splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]) + "\n"
    return source


def program_fingerprint(source: str, domain: str) -> str:
    """Group equivalent Python ASTs; retain literal bytes for other languages."""
    if domain == "python":
        try:
            source = ast.dump(ast.parse(source), include_attributes=False)
        except SyntaxError:
            pass
    return digest({"domain": domain, "source": source})


def deterministic_split(group_id: str, development_fraction=.1, salt="scopelock-v2-public-v1") -> str:
    if not 0 <= development_fraction <= 1:
        raise ValueError("Development fraction must lie in [0,1]")
    value = int(hashlib.sha256((salt + ":" + group_id).encode()).hexdigest()[:16], 16) / 2**64
    return "development" if value < development_fraction else "test"


def structural_audit(source: str, domain: str, context: dict | None = None) -> dict:
    from scopelock.pdg import extract_pdg
    try:
        graph = extract_pdg(source, domain, context=context) if context is not None else extract_pdg(source, domain)
        unresolved = getattr(graph, "unresolved_dependencies", ())
        return {"syntax_supported": True, "unit_count": len(graph.units),
                "dependency_model_complete": getattr(graph, "complete_for_fragment", None),
                "unresolved_dependencies": len(unresolved),
                "graph_sha256": graph.digest() if callable(getattr(graph, "digest", None)) else None,
                "note": "Source-only graph audit; no gold localization and no semantic proof"}
    except (SyntaxError, ValueError, KeyError, TypeError, NotImplementedError) as exc:
        return {"syntax_supported": False, "unit_count": 0, "dependency_model_complete": False,
                "reason": type(exc).__name__ + ": " + str(exc)[:240]}


def deduplicate(tasks: list[dict]) -> dict:
    """Annotate duplicates, retaining every row and inherited native split.

    Exact model inputs define duplicate tasks. Source fingerprints define program
    groups, so alternate instructions cannot straddle a new derived split.
    """
    seen, duplicates = {}, []
    for task in sorted(tasks, key=lambda t: t["task_id"]):
        fp = digest({k: v for k, v in model_view(task).items() if k not in ("task_id", "dataset")})
        task["input_fingerprint"] = fp
        task["canonical_task_id"] = seen.setdefault(fp, task["task_id"])
        if task["canonical_task_id"] != task["task_id"]:
            duplicates.append({"task_id": task["task_id"], "canonical_task_id": task["canonical_task_id"]})
    groups = {}
    for task in tasks:
        groups.setdefault(task["group_id"], set()).add(task["split"])
    overlap = sorted(group for group, splits in groups.items() if len(splits) > 1)
    return {"raw_rows": len(tasks), "unique_task_inputs": len(seen), "unique_program_groups": len(groups),
            "duplicate_rows": duplicates, "cross_split_program_groups": overlap}


def _base_task(task_id, dataset, domain, source, instruction, group_id, split):
    return {"task_id": task_id, "dataset": dataset, "domain": domain, "original_source": source,
            "instruction": instruction, "group_id": group_id, "split": split,
            "main_campaign_eligible": False, "readiness": "requires frozen V2 protocol and independent review"}


def prepare_canitedit(source: Path) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq
    tasks, fixtures = [], {}
    for row in pq.read_table(source).to_pylist():
        group = "python_program_" + program_fingerprint(row["before"], "python")
        task_id = "canitedit_" + str(row["id"]) + "_descriptive"
        task = _base_task(task_id, "canitedit", "python", row["before"], row["instruction_descriptive"], group, "test")
        task["native_id"] = str(row["id"])
        task["source_audit"] = structural_audit(row["before"], "python")
        task["oracle_ref"] = task_id
        tasks.append(task)
        fixtures[task_id] = {"gold_source": row["after"], "tests": row["tests"], "kind": "canitedit",
                             "original_source": row["before"], "eligible": False,
                             "preservation_note": "Functional-test fixture only; V2 preservation requires separate declared contracts",
                             "license_usage": "evaluation_only", "source_name": "canitedit"}
    return tasks, fixtures


def evaluate_canitedit_candidate(fixture: dict, candidate: str, oracle_python: str | None = None,
                                 timeout: float = 30) -> dict:
    """Execute original functional tests. Do not infer semantic preservation."""
    from .sandbox import evaluate_isolated
    safe = {key: value for key, value in fixture.items() if key != "gold_source"}
    result = evaluate_isolated({"candidate": candidate, "fixture": safe}, timeout,
                               python_executable=oracle_python)
    # The legacy worker's joint flag combines a different preservation metric;
    # it cannot serve as a V2 certification or preservation endpoint.
    return {"status": result["status"], "valid": result.get("valid", False),
            "target_pass": result.get("target_pass", False), "error": result.get("error"),
            "test_log": result.get("test_log", ""), "oracle_wall_seconds": result.get("oracle_wall_seconds"),
            "worker_returncode": result.get("worker_returncode"), "isolation": result.get("isolation"),
            "evidence_status": "TESTED" if result["status"] == "ok" else "UNKNOWN",
            "preservation_status": "UNKNOWN", "claim": "Original finite functional tests only"}


def _jsonl_rows(path: Path):
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                return
            if line.strip():
                yield offset, len(line), json.loads(line)


def prepare_codeeditorbench(path: Path, name: str) -> tuple[list[dict], dict, dict]:
    """A Python input adapter, with official evaluator execution explicitly pending."""
    tasks, handles, counts = [], {}, Counter()
    for offset, length, row in _jsonl_rows(path):
        counts["native_rows"] += 1
        language = row.get("code_language", row.get("source_lang", row.get("language", ""))).lower()
        counts["language:" + language] += 1
        if language not in ("python", "python3"):
            continue
        task_id = name + "_" + str(row["idx"])
        if name == "code_debug_plus":
            source = row["incorrect_solutions"]
            instruction = "Repair the Python program. Return the corrected program and preserve the intended input/output interface."
            public = {"input": row.get("public_tests_input"), "output": row.get("public_tests_output")}
        elif name == "code_polishment_plus":
            source = row["source_code"]
            instruction = "Optimize this Python program's runtime while preserving its input/output behavior."
            public = {"input": row.get("public_tests_input"), "output": row.get("public_tests_output")}
        elif name == "code_switch_plus":
            source = row["similar_source_code"]
            instruction = "Modify the program to satisfy this new requirement:\n" + row["target_content"]
            public = {"input": row.get("public_target_tests_input"), "output": row.get("public_target_tests_output")}
        else:
            raise ValueError("Unsupported CodeEditorBench scenario")
        source = remove_outer_fence(source)
        group = "python_program_" + program_fingerprint(source, "python")
        task = _base_task(task_id, "codeeditorbench_python_derived_adapter", "python", source, instruction,
                          group, deterministic_split(group))
        task.update(public_examples=public, source_audit=structural_audit(source, "python"),
                    oracle_ref=task_id, evaluation_status="official Docker/HUSTOJ evaluator not run",
                    native_split="Plus file; no official development/test subdivision supplied")
        tasks.append(task)
        # Private test material can be large. Reference its pinned bytes, not a
        # second redistributed copy. The handle is never included in model_view.
        handles[task_id] = {"kind": "native_codeeditorbench_row", "source_name": name,
                            "offset": offset, "length": length, "native_idx": row["idx"],
                            "row_sha256": hashlib.sha256(path_row_bytes(path, offset, length)).hexdigest()}
    return tasks, handles, dict(counts)


def path_row_bytes(path: Path, offset: int, length: int) -> bytes:
    if offset < 0 or length < 1:
        raise ValueError("Invalid source row interval")
    with path.open("rb") as stream:
        stream.seek(offset)
        result = stream.read(length)
    if len(result) != length:
        raise ValueError("Truncated source row")
    return result


def load_evaluator_row(handle: dict, cache: Path, sources: dict) -> dict:
    """Evaluator-only API; verifies both full source and row integrity."""
    path = fetch_source(handle["source_name"], cache, sources)
    raw = path_row_bytes(path, handle["offset"], handle["length"])
    if hashlib.sha256(raw).hexdigest() != handle["row_sha256"]:
        raise ValueError("Evaluator row digest mismatch")
    row = json.loads(raw)
    if row["idx"] != handle["native_idx"]:
        raise ValueError("Evaluator native ID mismatch")
    return row


def prepare_swe_lite(path: Path, split: str) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq
    tasks, fixtures = [], {}
    for row in pq.read_table(path).to_pylist():
        task_id = row["instance_id"]
        task = _base_task(task_id, "swe_bench_lite", "repository", "", row["problem_statement"],
                          row["repo"] + ":" + row["base_commit"], split)
        task.update(repository=row["repo"], base_commit=row["base_commit"], oracle_ref=task_id,
                    evaluation_status="official SWE-bench harness not run",
                    readiness="repository loading, automatic localization, and official harness required")
        tasks.append(task)
        fixtures[task_id] = {key: row[key] for key in ("patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS",
                                                       "version", "environment_setup_commit")}
        fixtures[task_id].update(kind="official_swe_bench_lite", source_name="swe_lite_" + ("dev" if split == "development" else "test"))
    return tasks, fixtures


_SQL_TOKEN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*[\s\S]*?\*/|(?:>=|<=|<>|!=|=|>|<)\s*(-?\d+)(?![\w.])")


def threshold_edit(query: str) -> tuple[str, str] | None:
    """One deterministic derived edit: increment an unquoted integer predicate.

    Original gold remains the original query. Quoted constants, identifiers,
    comments, fractional literals and exponents are not edited.
    """
    for match in _SQL_TOKEN.finditer(query):
        if match.group(1) is not None:
            start, end = match.span(1)
            old = int(match.group(1)); changed = str(old + 1)
            before = query[:start] + changed + query[end:]
            instruction = f"Restore the first numeric comparison threshold from {changed} to {old}. Preserve all other query behavior and output column names."
            return before, instruction
    return None


def _query_rows(path: Path, query: str):
    # Read-only URI and authorizer block mutations and extension loading. This
    # is concrete finite database execution, never universal SQL equivalence.
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    forbidden = {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE,
                 sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH, sqlite3.SQLITE_PRAGMA}
    db.set_authorizer(lambda action, a, b, c, d: sqlite3.SQLITE_DENY if action in forbidden else sqlite3.SQLITE_OK)
    ticks = [0]
    def progress():
        ticks[0] += 1
        return ticks[0] > 10000
    db.set_progress_handler(progress, 1000)
    try:
        cursor = db.execute(query)
        rows = cursor.fetchmany(100001)
        if len(rows) > 100000:
            raise ValueError("Query output exceeds 100000-row audit limit")
        return [x[0] for x in cursor.description], sorted(rows, key=repr)
    finally:
        db.close()


def prepare_spider_derived(path: Path, split: str, database_root: Path | None = None):
    import pyarrow.parquet as pq
    tasks, fixtures, counts = [], {}, Counter()
    for index, row in enumerate(pq.read_table(path).to_pylist()):
        counts["native_rows"] += 1
        change = threshold_edit(row["query"])
        if change is None:
            counts["excluded_no_supported_threshold"] += 1
            continue
        before, instruction = change
        task_id = "spider_threshold_" + split + "_" + str(index)
        task = _base_task(task_id, "spider_derived_threshold_edit", "sql", before, instruction,
                          "spider_db_" + row["db_id"], split)
        task.update(db_id=row["db_id"], oracle_ref=task_id, source_audit=structural_audit(before, "sql"),
                    derived_benchmark=True, native_question=row["question"],
                    evaluation_status="database and differential controls pending")
        fixture = {"kind": "derived_spider_sql", "gold_source": row["query"], "db_id": row["db_id"],
                   "native_row_index": index, "source_name": "spider_train" if split == "development" else "spider_validation",
                   "derivation": "first integer comparison incremented by one", "evidence_status": "UNKNOWN"}
        if database_root is not None:
            database = database_root / row["db_id"] / (row["db_id"] + ".sqlite")
            if database.is_file():
                fixture["database_sha256"] = sha256_file(database)
                try:
                    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
                    try:
                        schema = db.execute("SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
                    finally:
                        db.close()
                    task["database_schema"] = [{"name": name, "create_sql": sql} for name, sql in schema]
                    task["source_audit"] = structural_audit(before, "sql", {"external_relations": [name for name, _ in schema]})
                    gold = _query_rows(database, row["query"])
                    old = _query_rows(database, before)
                    fixture.update(gold_executes=True, unchanged_distinguished=gold != old,
                                   evidence_status="TESTED", comparison="columns and unordered row multiset on one database")
                    task["evaluation_status"] = "finite database controls passed" if gold != old else "unchanged query not distinguished"
                except (sqlite3.Error, ValueError) as exc:
                    fixture.update(evidence_status="UNKNOWN", control_error=str(exc))
        tasks.append(task); fixtures[task_id] = fixture
    return tasks, fixtures, dict(counts)


def prepare_terraform_derived(chain: Path, null: Path):
    """Two licensed upstream fixtures; both remain development case studies."""
    tasks, fixtures = [], {}
    cases = [
        ("terraform_chain_input", chain, 'resource "terraform_data" "a" {\n}',
         'resource "terraform_data" "a" {\n  input = "scopelock-updated"\n}', "terraform_data.a"),
        ("terraform_null_input", null, "input            = null", 'input            = "scopelock-updated"', "terraform_data.foo"),
    ]
    for task_id, path, old, new, unit in cases:
        source = path.read_text()
        if source.count(old) != 1:
            raise ValueError("Pinned Terraform fixture changed")
        task = _base_task(task_id, "public_terraform_derived", "iac", source,
                          f'Set the input attribute of {unit} to the literal string "scopelock-updated". Preserve every other resource and output.',
                          "terraform_fixture_" + sha256_file(path), "development")
        task.update(source_audit=structural_audit(source, "iac"), oracle_ref=task_id, derived_benchmark=True,
                    evaluation_status="terraform validate and target-attribute controls pending")
        tasks.append(task)
        fixtures[task_id] = {"kind": "derived_terraform_input", "gold_source": source.replace(old, new),
                             "target_unit": unit, "target_input": "scopelock-updated", "source_name": "terraform_chain" if path == chain else "terraform_null",
                             "license": "MPL-2.0", "modified_source_notice": "ScopeLock adds or changes one input attribute in the reference edit."}
    return tasks, fixtures


def validate_terraform_fixture(source: str, terraform_executable: str) -> dict:
    """Syntax/reference validation only; never init an external provider or apply.

    Restrict accepted configuration to the built-in terraform_data provider and
    outputs. Reject providers, modules, backends, data sources and provisioners.
    """
    import hcl2
    parsed = hcl2.loads(source)
    if set(parsed) - {"resource", "output"}:
        raise ValueError("Only built-in resources and outputs are permitted in this validator")
    for item in parsed.get("resource", []):
        if set(item) != {"terraform_data"}:
            raise ValueError("External provider is not allowed")
        for body in item["terraform_data"].values():
            if "provisioner" in body or "connection" in body:
                raise ValueError("Provisioners and connections are not allowed")
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("bubblewrap is required for isolated Terraform validation")
    executable = Path(terraform_executable).resolve(strict=True)
    from .sandbox import _seccomp_file
    with tempfile.TemporaryDirectory(prefix="scopelock-tf-validate-") as td:
        Path(td, "main.tf").write_text(source)
        policy = Path(td, "seccomp.bpf")
        _seccomp_file(policy)
        args = [bwrap, "--unshare-all", "--share-net", "--die-with-parent", "--new-session", "--clearenv",
                "--dir", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--tmpfs", "/work", "--chdir", "/work",
                "--ro-bind", str(executable), "/tools/terraform", "--ro-bind", str(Path(td, "main.tf")), "/work/main.tf",
                "--setenv", "HOME", "/work", "--setenv", "TMPDIR", "/tmp",
                "--setenv", "CHECKPOINT_DISABLE", "1", "--setenv", "TF_IN_AUTOMATION", "1"]
        for path in ("/usr", "/lib", "/lib64"):
            if Path(path).exists():
                args += ["--ro-bind", path, path]
        with policy.open("rb") as filt:
            result = subprocess.run(args + ["--seccomp", str(filt.fileno()), "/tools/terraform", "validate", "-json"],
                                    env={"PATH": "/usr/bin:/bin"}, pass_fds=(filt.fileno(),),
                                    capture_output=True, text=True, timeout=30)
        with policy.open("rb") as filt:
            formatting = subprocess.run(args + ["--seccomp", str(filt.fileno()), "/tools/terraform", "fmt", "-check", "-diff", "-no-color"],
                                        env={"PATH": "/usr/bin:/bin"}, pass_fds=(filt.fileno(),),
                                        capture_output=True, text=True, timeout=30)
        report = json.loads(result.stdout)
        return {"valid": bool(report["valid"]), "error_count": report["error_count"],
                "diagnostics": report.get("diagnostics", []), "returncode": result.returncode,
                "format_check": {"returncode": formatting.returncode, "canonical_format": formatting.returncode == 0,
                                 "diff": formatting.stdout, "stderr": formatting.stderr,
                                 "note": "Style diagnostic only; source is not reformatted and score is unchanged"},
                "evidence_status": "TESTED", "scope": "terraform validate only; no plan or apply"}


def evaluate_terraform_edit(original: str, candidate: str, fixture: dict, terraform_executable: str) -> dict:
    """Check the requested input and all other parsed configuration invariants."""
    import copy
    import hcl2
    before, after = hcl2.loads(original), hcl2.loads(candidate)
    def inputs(config):
        return {kind + "." + name: body for resource in config.get("resource", [])
                for kind, entries in resource.items() for name, body in entries.items()}
    resources = inputs(after)
    target = fixture["target_unit"]
    target_pass = resources.get(target, {}).get("input") == fixture["target_input"]
    protected_before, protected_after = copy.deepcopy(before), copy.deepcopy(after)
    for config in (protected_before, protected_after):
        if target in inputs(config):
            inputs(config)[target].pop("input", None)
    # Python dict equality conflates Boolean and numeric values (True == 1),
    # while HCL treats them as distinct types. Compare canonical typed JSON of
    # the parsed observations; this remains a concrete parsed-value check.
    preservation = json.dumps(protected_before, sort_keys=True, allow_nan=False) == json.dumps(protected_after, sort_keys=True, allow_nan=False)
    validation = validate_terraform_fixture(candidate, terraform_executable)
    return {"target_pass": target_pass, "preservation_pass": preservation,
            "joint_success": validation["valid"] and target_pass and preservation,
            "validation": validation, "evidence_status": "TESTED",
            "claim": "Finite parsed configuration invariants and CLI validation; no deployed-state or cloud behavior guarantee"}


def write_prepared(out: Path, tasks: list[dict], fixtures: dict, provenance: dict, extra: dict | None = None):
    audit = deduplicate(tasks)
    write_jsonl(out / "tasks.jsonl", tasks)
    write_json(out / "evaluator.json", fixtures)
    summary = {}
    for name in sorted({t["dataset"] for t in tasks}):
        rows = [t for t in tasks if t["dataset"] == name]
        summary[name] = {"rows": len(rows), "unique_model_inputs": len({t["input_fingerprint"] for t in rows}),
                         "groups": len({t["group_id"] for t in rows}),
                         "syntax_supported": sum(t.get("source_audit", {}).get("syntax_supported", False) for t in rows),
                         "dependency_model_completeness": dict(Counter(str(t.get("source_audit", {}).get("dependency_model_complete", "not_audited")) for t in rows)),
                         "main_campaign_eligible": sum(t["main_campaign_eligible"] for t in rows)}
    report = {**audit, "preparation_summary": summary,
              "by_dataset": dict(Counter(t["dataset"] for t in tasks)),
              "by_split": dict(Counter(t["split"] for t in tasks)), "source_provenance": provenance,
              "model_visible_fields": sorted(MODEL_FIELDS), "main_campaign_ready": False,
              "reason": "Data preparation and source audits only. Independent review, executable oracle controls, model compatibility and protocol freeze are separate gates.",
              "file_sha256": {n: sha256_file(out / n) for n in ("tasks.jsonl", "evaluator.json")}, **(extra or {})}
    write_json(out / "manifest.json", report)
    return report
