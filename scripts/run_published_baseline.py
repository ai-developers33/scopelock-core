#!/usr/bin/env python3
"""Run the pinned RepoGraph Agentless scaffold with local inference, or test it.

Live execution is disabled until model identity and execution isolation have
been implemented and independently reviewed. Dry runs plan development tasks;
the fixture mode exercises adapters with fixed responses, without an LLM.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import ipaddress
import json
import os
import pickle
import re
import runpy
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

try:
    from .prepare_published_baselines import CONFIG, ROOT, read_config, run, sha256, verify_prepared
except ImportError:
    from prepare_published_baselines import CONFIG, ROOT, read_config, run, sha256, verify_prepared

GOLD_FIELDS = {"patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "gold", "solution", "hints_text"}
TASK_FIELDS = {"instance_id", "repo", "base_commit", "problem_statement", "split", "dataset"}
TRANSPORT = None
FIXTURE_SOURCE = "def add(a, b):\n    return a - b\n\n\ndef total(values):\n    return add(values[0], values[1])\n"


def validate_execution_mode(*, fixture: bool, dry_run: bool = False):
    """A requested model revision or ordinary subprocess is not runtime evidence."""
    if not fixture and not dry_run:
        raise RuntimeError(
            "LIVE_PUBLISHED_BASELINE_EXECUTION_DISABLED: runtime weight/tokenizer "
            "identity, isolated repository execution, and independent pilot approval "
            "are not implemented. Only --dry-run or the fixed --fixture is supported."
        )


def validate_fixture_checkout(task, checkout: Path):
    """Limit the unsandboxed CodeGraph fixture path to our known literal source."""
    if (task["instance_id"] != "adapter__fixture-1" or task["repo"] != "adapter/fixture"
            or task["dataset"] != "ADAPTER_TEST_NOT_BENCHMARK"):
        raise ValueError("Fixture mode cannot run benchmark repositories")
    if run(["git", "rev-parse", "HEAD"], checkout) != task["base_commit"]:
        raise ValueError("Fixture base commit mismatch")
    if run(["git", "ls-files", "-z"], checkout).split("\x00") != ["src/mathops.py", ""]:
        raise ValueError("Unexpected tracked fixture files")
    source = checkout / "src" / "mathops.py"
    if source.is_symlink() or source.read_bytes() != FIXTURE_SOURCE.encode():
        raise ValueError("Fixture source differs from the built-in non-executing example")
    # CodeGraph traverses the checkout. Extra files, including untracked imports,
    # must not reach its upstream import-executing discovery routine.
    actual = {str(path.relative_to(checkout)) for path in checkout.rglob("*")
              if path.is_file() and ".git" not in path.relative_to(checkout).parts}
    if actual != {"src/mathops.py"}:
        raise ValueError("Unexpected untracked fixture files")


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def validate_tasks(rows: list[dict]) -> list[dict]:
    if not rows:
        raise ValueError("Empty task manifest")
    seen = set()
    for row in rows:
        if GOLD_FIELDS & row.keys() or set(row) - TASK_FIELDS:
            raise ValueError("Use a generation-only manifest with no gold answers or hidden test fields")
        if TASK_FIELDS - row.keys():
            raise ValueError("Task manifest misses required provenance fields")
        task_id = row["instance_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id) or task_id in seen:
            raise ValueError("Unsafe or duplicate task ID")
        seen.add(task_id)
        if row["split"] != "development":
            raise ValueError("This runner supports development pilots only; main evaluation is gated separately")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", row["repo"]):
            raise ValueError("Invalid repository identifier")
        if not re.fullmatch(r"[0-9a-f]{40}", row["base_commit"]):
            raise ValueError("Repository base commit must be immutable")
        if not isinstance(row["problem_statement"], str) or not row["problem_statement"].strip():
            raise ValueError("Missing instruction")
    return rows


def validate_model(model: dict):
    for field in ("id", "revision", "tokenizer_revision", "quantization", "dtype"):
        if not isinstance(model.get(field), str) or not model[field]:
            raise ValueError(f"Missing model metadata: {field}")
    for field in ("revision", "tokenizer_revision"):
        if not re.fullmatch(r"[0-9a-f]{40}", model[field]):
            raise ValueError(f"Unpinned model metadata: {field}")
    return model


def validate_endpoint(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "http" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Use an unauthenticated http loopback endpoint")
    host = parsed.hostname
    if host != "localhost":
        try:
            if not ipaddress.ip_address(host).is_loopback:
                raise ValueError("Remote model endpoints are not authorized by this adapter")
        except (ValueError, TypeError) as exc:
            raise ValueError("Only localhost or a literal loopback IP is permitted") from exc
    if parsed.path.rstrip("/") != "/v1":
        raise ValueError("Endpoint must end in /v1")
    return url.rstrip("/")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        raise ValueError("Model endpoint redirects are not permitted")


def messages_for(message):
    if isinstance(message, str):
        return [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": message}]
    return message


def fixture_count(messages):
    """Deliberately fake accounting only for adapter tests, never for live runs."""
    return sum(len(m["content"].encode()) for m in messages) // 4 + len(messages) * 3


class LocalTransport:
    def __init__(self, endpoint, model, tokenizer, parameters, trace, fixture=False):
        validate_execution_mode(fixture=fixture)
        self.endpoint = validate_endpoint(endpoint)
        self.model, self.tokenizer, self.parameters = model, tokenizer, parameters
        self.trace, self.fixture = Path(trace), fixture
        self.counter = 0
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        if not fixture and tokenizer is None:
            raise ValueError("Live inference requires the actual pinned tokenizer")

    def count(self, messages):
        messages = messages_for(messages)
        if self.fixture:
            return fixture_count(messages)
        return len(self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    def record(self, row):
        self.trace.parent.mkdir(parents=True, exist_ok=True)
        with self.trace.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def request(self, config):
        messages = config["messages"]
        if config["model"] != self.model["id"]:
            raise ValueError("Upstream model substitution was not applied")
        n, cap = config.get("n", 1), config["max_tokens"]
        if not isinstance(n, int) or not 1 <= n <= self.parameters["repair_samples"]:
            raise ValueError("Unexpected number of samples")
        prompt_tokens = self.count(messages)
        if prompt_tokens + cap > self.parameters["max_context_tokens"]:
            raise ValueError("CONTEXT_OVERFLOW: retain this task as a failed pilot record")
        choices, total_prompt, total_completion = [], 0, 0
        for sample in range(n):
            payload = {**config, "n": 1, "seed": self.parameters["seed"] + self.counter, "top_p": 1.0}
            self.counter += 1
            success = False
            for attempt in range(self.parameters["max_request_attempts"]):
                start = time.monotonic()
                record = {"record_kind": "ADAPTER_TEST" if self.fixture else "LIVE_INFERENCE",
                          "sample_index": sample, "attempt": attempt,
                          "local_prompt_tokens": prompt_tokens, "request": payload}
                try:
                    req = urllib.request.Request(self.endpoint + "/chat/completions",
                            json.dumps(payload).encode(), {"Content-Type": "application/json"})
                    with self.opener.open(req, timeout=self.parameters["request_timeout_seconds"]) as response:
                        result = json.load(response)
                    record["response"] = result
                    if result.get("model") != self.model["id"]:
                        raise ValueError("Endpoint returned a different model identifier")
                    if len(result.get("choices", [])) != 1:
                        raise ValueError("Expected exactly one serialized completion")
                    content = result["choices"][0]["message"]["content"]
                    usage = result["usage"]
                    if not isinstance(content, str):
                        raise ValueError("Completion content must be text")
                    if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("prompt_tokens", "completion_tokens")):
                        raise ValueError("Actual nonnegative token usage is required")
                    if usage["prompt_tokens"] != prompt_tokens:
                        raise ValueError("Endpoint token accounting differs from the pinned chat tokenizer")
                    if usage["completion_tokens"] > cap:
                        raise ValueError("Endpoint exceeded requested output budget")
                    choices.append(SimpleNamespace(message=SimpleNamespace(content=content)))
                    total_prompt += usage["prompt_tokens"]
                    total_completion += usage["completion_tokens"]
                    record["status"] = "RETURNED"
                    success = True
                except (urllib.error.URLError, TimeoutError) as exc:
                    record.update(status="TRANSPORT_ERROR", error=str(exc))
                    if isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                        raise
                    if attempt + 1 == self.parameters["max_request_attempts"]:
                        raise
                except Exception as exc:
                    record.update(status="INVALID_RESPONSE", error=str(exc))
                    raise
                finally:
                    record["elapsed_seconds"] = time.monotonic() - start
                    self.record(record)
                if success:
                    break
            if not success:
                raise RuntimeError("Exhausted bounded model request attempts")
        # Every serialized prefill is counted; no cache-reuse assumption.
        return SimpleNamespace(choices=choices, usage=SimpleNamespace(
            prompt_tokens=total_prompt, completion_tokens=total_completion))


def count_prompt_tokens(message):
    if TRANSPORT is None:
        raise RuntimeError("No model transport installed")
    return TRANSPORT.count(message)


def request_chatgpt_engine(config):
    if TRANSPORT is None:
        raise RuntimeError("No model transport installed")
    return TRANSPORT.request(config)


def prepare_task_data(task, checkout: Path, destination: Path):
    """Normalize source paths once; use upstream Python parsing and CodeGraph."""
    from get_repo_structure.get_repo_structure import parse_python_file
    from construct_graph import CodeGraph
    tracked = run(["git", "ls-files", "-z"], checkout).split("\x00")
    structure, python_files, source_files = {}, [], {}
    for name in tracked:
        if not name:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_./+-]+", name) or ".." in Path(name).parts:
            raise ValueError(f"Unsupported source path for upstream shell-based patch processing: {name}")
        source = checkout / name
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Unsupported symlink/submodule in benchmark snapshot: {name}")
        source_files[name] = sha256(source.read_bytes())
        current = structure
        for part in Path(name).parts[:-1]:
            current = current.setdefault(part, {})
        current[Path(name).name] = {}
        if name.endswith(".py"):
            classes, functions, lines = parse_python_file(str(source))
            if not lines and source.read_bytes().strip():
                raise ValueError(f"Upstream Python parser could not parse {name}")
            current[Path(name).name] = {"classes": classes, "functions": functions, "text": lines}
            if task["instance_id"].startswith("pytest") or "test" not in name:
                python_files.append(str(source))
    if not python_files:
        raise ValueError("No compatible Python source files")
    warnings = []
    graph = CodeGraph(root=str(checkout), io=SimpleNamespace(tool_error=warnings.append))
    # Upstream create_structure puts root files under the repository basename;
    # graph tags use repository-relative paths. Supply the same normalized tree.
    graph.structure = structure
    tags, network = graph.get_code_graph(python_files)
    if any(not isinstance(tag, dict) for tag in tags):
        raise ValueError("Unexpected upstream tag format")
    for tag in tags:
        if isinstance(tag["line"], (list, tuple)):
            tag["upstream_line_span"] = tag["line"]
            # Definition ranges come from AST (1-based); reference ranges come
            # from tree-sitter (0-based). The retrieval consumer needs one int.
            tag["line"] = tag["line"][0] + (1 if tag["kind"] == "ref" else 0)
    destination.mkdir(parents=True, exist_ok=True)
    graph_dir = destination / "graph"
    graph_dir.mkdir()
    identity = task["instance_id"]
    write_json(destination / f"{identity}.json", {**task, "structure": structure})
    write_json(graph_dir / f"tags_{identity}.json", tags)
    with (graph_dir / f"{identity}.pkl").open("wb") as f:
        pickle.dump(network, f)
    write_json(destination / "input_provenance.json", {
        "base_commit": task["base_commit"], "source_sha256": source_files,
        "graph_nodes": network.number_of_nodes(), "graph_edges": network.number_of_edges(),
        "tag_count": len(tags), "warnings": warnings,
        "root_path_normalization": True,
        "reference_line_normalization": "tree-sitter start +1; original span retained",
        "graph_semantics": "upstream CodeGraph; no claim of complete dependency analysis",
    })


def stage_arguments(stage, arm, parameters, model_id):
    graph = ["--repo_graph"] if arm == "repograph_local" else []
    if stage == "localize":
        return ["--file_level", "--related_level", "--fine_grain_line_level", "--compress",
                "--output_folder=location", f"--top_n={parameters['top_n']}",
                f"--context_window={parameters['context_window_source_lines']}", *graph]
    if stage == "repair":
        return ["--loc_file=location/loc_outputs.jsonl", "--output_folder=repair", "--loc_interval",
                f"--top_n={parameters['top_n']}", f"--context_window={parameters['context_window_source_lines']}",
                f"--max_samples={parameters['repair_samples']}", "--cot", "--diff_format",
                "--gen_and_process", f"--model={model_id}", *graph]
    if stage == "rerank":
        # Upstream --plausible only consults hardcoded True values, not test runs.
        return ["--patch_folder=repair", f"--num_samples={parameters['repair_samples']}",
                "--deduplicate", "--output_file=all_preds.jsonl"]
    raise ValueError(stage)


def worker(args):
    global TRANSPORT
    validate_execution_mode(fixture=args.fixture)
    root, _ = verify_prepared(args.work_dir)
    sys.path[:0] = [str(root), str(root / "agentless"), str(root / "repograph")]
    task = validate_tasks(json.loads(args.task_file.read_text()))[0]
    if args.worker == "prepare":
        validate_fixture_checkout(task, args.checkout)
        prepare_task_data(task, args.checkout, Path.cwd() / "repo_structures")
        return
    import datasets
    # The upstream loader receives only the declared generation-visible task.
    datasets.load_dataset = lambda *a, **kw: [task]
    model = validate_model(json.loads(args.model_config.read_text()))
    tokenizer = None
    if not args.fixture:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model.get("tokenizer_id", model["id"]),
                        revision=model["tokenizer_revision"], trust_remote_code=False)
        write_json(Path(f"tokenizer_{args.worker}.json"), {
            "revision": model["tokenizer_revision"], "class": type(tokenizer).__name__,
            "chat_template_sha256": sha256(str(tokenizer.chat_template).encode())})
    params = read_config()["parameters"]
    TRANSPORT = LocalTransport(args.endpoint, model, tokenizer, params,
                               Path(f"inference_{args.worker}.jsonl"), args.fixture)
    sys.modules["scopelock_published_adapter"] = sys.modules[__name__]
    os.environ["SCOPELOCK_BASELINE_MODEL"] = model["id"]
    os.environ["SCOPELOCK_CONTEXT_TOKENS"] = str(params["max_context_tokens"])
    os.environ["PROJECT_FILE_LOC"] = str(Path.cwd() / "repo_structures")
    paths = {"localize": "agentless/fl/localize.py", "repair": "agentless/repair/repair.py",
             "rerank": "agentless/repair/rerank.py"}
    entrypoint = root / paths[args.worker]
    sys.argv = [str(entrypoint), *stage_arguments(args.worker, args.arm, params, model["id"])]
    runpy.run_path(str(entrypoint), run_name="__main__")


def execute_stage(command, cwd, log, timeout):
    env = os.environ.copy()
    env["PATH"] = str(Path(command[0]).parent) + os.pathsep + env.get("PATH", "")
    env.update(GIT_AUTHOR_NAME="ScopeLock adapter", GIT_COMMITTER_NAME="ScopeLock adapter",
               GIT_AUTHOR_EMAIL="adapter@example.invalid", GIT_COMMITTER_EMAIL="adapter@example.invalid")
    start = time.monotonic()
    with log.open("w") as f:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise TimeoutError(f"Stage exceeded {timeout}s; see {log}")
    if code:
        raise RuntimeError(f"Stage exited {code}; see {log}")
    return {"command": command, "elapsed_seconds": time.monotonic() - start,
            "exit_code": code, "log_sha256": sha256(log.read_bytes())}


class FixtureHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = request["messages"][-1]["content"]
        if "SEARCH/REPLACE" in prompt:
            answer = "```python\n### src/mathops.py\n<<<<<<< SEARCH\n    return a - b\n=======\n    return a + b\n>>>>>>> REPLACE\n```"
        elif "Repository Structure" in prompt:
            answer = "src/mathops.py"
        elif "skeleton" in prompt.lower() or "function" in prompt.lower():
            answer = "```\nsrc/mathops.py\nfunction: add\n```"
        else:
            answer = "```\nsrc/mathops.py\nline: 2\n```"
        payload = {"model": request["model"], "choices": [{"message": {"content": answer}}],
                   "usage": {"prompt_tokens": fixture_count(request["messages"]),
                             "completion_tokens": len(answer.encode()) // 4}}
        encoded = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


@contextlib.contextmanager
def fixture_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def create_fixture(work_dir):
    checkout = work_dir / "adapter-fixture-repo"
    if checkout.exists():
        raise FileExistsError("Choose a fresh output directory for the fixture")
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "mathops.py").write_text(FIXTURE_SOURCE)
    run(["git", "init", "--quiet"], checkout)
    run(["git", "add", "."], checkout)
    run(["git", "-c", "user.name=ScopeLock adapter", "-c", "user.email=adapter@example.invalid",
         "commit", "--quiet", "-m", "Adapter fixture only"], checkout)
    task = {"instance_id": "adapter__fixture-1", "repo": "adapter/fixture",
            "base_commit": run(["git", "rev-parse", "HEAD"], checkout),
            "problem_statement": "Fix add so it adds its two arguments.",
            "split": "development", "dataset": "ADAPTER_TEST_NOT_BENCHMARK"}
    model = {"id": "adapter-test/fixed-responses", "revision": "0" * 40,
             "tokenizer_revision": "0" * 40, "quantization": "none; no model",
             "dtype": "none; fixed-response transport test"}
    return [task], model, checkout


def drive(args, tasks, model, fixture_checkout=None):
    validate_execution_mode(fixture=args.fixture, dry_run=args.dry_run)
    if args.fixture:
        if fixture_checkout is None or len(tasks) != 1:
            raise ValueError("Fixture mode requires the one built-in fixture checkout")
        validate_fixture_checkout(tasks[0], fixture_checkout)
    root, provenance = verify_prepared(args.work_dir)
    config = read_config()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError("Output directories are immutable; choose a new path")
    output.mkdir(parents=True)
    model_path = output / "model.json"
    write_json(model_path, model)
    write_json(output / "task_manifest.json", tasks)
    runner_identity = sha256(Path(__file__).read_bytes())
    manifest = {"record_kind": "ADAPTER_TEST" if args.fixture else "DRY_RUN_PLAN",
                "official_evaluation": "NOT_RUN", "upstream_commit": provenance["upstream_commit"],
                "source_sha256": provenance["adapted_source"]["sha256"],
                "runner_sha256": runner_identity, "config_sha256": sha256(CONFIG.read_bytes()),
                "parameters": config["parameters"], "model": model, "tasks": tasks,
                "model_metadata_kind": "NO_MODEL_FIXED_RESPONSES" if args.fixture else "REQUESTED_NOT_OBSERVED",
                "live_execution_supported": False,
                "claims_faithful_original_paper_reproduction": False,
                "planned_records": len(tasks) * len(config["arms"]),
                "endpoint": args.endpoint, "dry_run": args.dry_run}
    write_json(output / "run_manifest.json", manifest)
    shutil.copyfile(args.work_dir / "source_provenance.json", output / "source_provenance.json")
    shutil.copyfile(args.work_dir / "adaptation.patch", output / "adaptation.patch")
    python = str(args.python or (args.work_dir / "venv" / "bin" / "python"))
    if not Path(python).is_file():
        raise FileNotFoundError("Prepare the baseline venv or supply --python")
    freeze = run([python, "-m", "pip", "freeze", "--all"])
    (output / "environment.lock").write_text(freeze + "\n")
    records, commands = [], []
    for task in tasks:
        data_dir = output / "inputs" / task["instance_id"]
        data_dir.mkdir(parents=True)
        task_path = data_dir / "task.json"
        write_json(task_path, [task])
        checkout = fixture_checkout or (args.work_dir / "benchmark-checkouts" / task["instance_id"])
        common = [python, str(Path(__file__).resolve()), "--work-dir", str(args.work_dir),
                  "--task-file", str(task_path), "--model-config", str(model_path), "--endpoint", args.endpoint]
        if args.fixture:
            common.append("--fixture")
        prep_cmd = [*common, "--worker=prepare", "--checkout", str(checkout)]
        commands.append({"cwd": str(data_dir), "command": prep_cmd})
        preparation_error = None
        if not args.dry_run:
            try:
                if not fixture_checkout:
                    checkout.parent.mkdir(parents=True, exist_ok=True)
                    if not checkout.exists():
                        run(["git", "clone", "--filter=blob:none", "--no-checkout",
                             f"https://github.com/{task['repo']}.git", str(checkout)])
                    if run(["git", "status", "--porcelain"], checkout):
                        raise ValueError("Benchmark checkout contains local changes")
                    run(["git", "checkout", "--detach", task["base_commit"]], checkout)
                if run(["git", "rev-parse", "HEAD"], checkout) != task["base_commit"]:
                    raise ValueError("Wrong benchmark base commit")
                execute_stage(prep_cmd, data_dir, data_dir / "prepare.log", config["parameters"]["stage_timeout_seconds"])
            except Exception as exc:
                preparation_error = str(exc)
        for arm in config["arms"]:
            run_dir = output / arm / task["instance_id"]
            run_dir.mkdir(parents=True)
            record = {"record_kind": manifest["record_kind"], "instance_id": task["instance_id"],
                      "arm": arm, "official_evaluation": "NOT_RUN", "status": "PLANNED", "stages": []}
            stage_commands = []
            for stage in ("localize", "repair", "rerank"):
                cmd = [*common, f"--worker={stage}", f"--arm={arm}"]
                commands.append({"cwd": str(run_dir), "command": cmd})
                stage_commands.append((stage, cmd))
            try:
                if preparation_error:
                    raise RuntimeError(preparation_error)
                if not args.dry_run:
                    shutil.copytree(data_dir / "repo_structures", run_dir / "repo_structures")
                    for stage, cmd in stage_commands:
                        record["stages"].append(execute_stage(cmd, run_dir, run_dir / f"{stage}.log",
                                                config["parameters"]["stage_timeout_seconds"]))
                    predictions = [json.loads(line) for line in (run_dir / "all_preds.jsonl").read_text().splitlines()]
                    if len(predictions) != 1 or predictions[0]["instance_id"] != task["instance_id"]:
                        raise ValueError("Upstream omitted or duplicated the declared task")
                    record.update(status="ADAPTER_TEST_ONLY" if args.fixture else "GENERATED_NOT_EVALUATED",
                                  patch_nonempty=bool(predictions[0]["model_patch"].strip()),
                                  patch_sha256=sha256(predictions[0]["model_patch"].encode()))
            except Exception as exc:
                record.update(status="FAILED", error=str(exc))
            records.append(record)
            with (output / "run_records.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
    write_json(output / "commands.json", commands)
    write_json(output / "completion.json", {"planned_records": manifest["planned_records"],
        "record_count": len(records), "failed_records": sum(r["status"] == "FAILED" for r in records),
        "official_evaluation": "NOT_RUN", "record_kind": manifest["record_kind"]})
    print(json.dumps({"output": str(output), "records": len(records),
                      "failed": sum(r["status"] == "FAILED" for r in records),
                      "kind": manifest["record_kind"], "official_evaluation": "NOT_RUN"}))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--python", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--fixture", action="store_true", help="Fixed-response adapter test; never an experiment")
    parser.add_argument("--worker", choices=("prepare", "localize", "repair", "rerank"), help=argparse.SUPPRESS)
    parser.add_argument("--checkout", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=("repograph_local", "agentless_host_local"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.work_dir = args.work_dir.resolve()
    if args.worker:
        worker(args)
        return
    if args.output is None:
        parser.error("--output is required")
    if args.fixture:
        # Fixture files live beside output to keep the output tree immutable.
        fixture_root = args.output.resolve().parent / (args.output.name + "-fixture")
        tasks, model, checkout = create_fixture(fixture_root)
        with fixture_server() as endpoint:
            args.endpoint = endpoint
            records = drive(args, validate_tasks(tasks), validate_model(model), checkout)
    else:
        if args.task_file is None or args.model_config is None:
            parser.error("Live/dry-run pilots require --task-file and --model-config")
        args.endpoint = validate_endpoint(args.endpoint)
        tasks = validate_tasks(json.loads(args.task_file.read_text()))
        model = validate_model(json.loads(args.model_config.read_text()))
        records = drive(args, tasks, model)
    if any(r["status"] == "FAILED" for r in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
