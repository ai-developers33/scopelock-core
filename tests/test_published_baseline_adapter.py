"""Adapter tests, including an opt-in upstream integration fixture (no LLM)."""
from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from scripts.run_published_baseline import (
    LocalTransport, create_fixture, drive, fixture_count, fixture_server,
    stage_arguments, validate_endpoint, validate_model, validate_tasks,
    validate_execution_mode, validate_fixture_checkout,
)
from scripts.prepare_published_baselines import read_config


def model():
    return {"id": "adapter-test/fixed-responses", "revision": "a" * 40,
            "tokenizer_revision": "b" * 40, "dtype": "none; test only", "quantization": "none"}


def task():
    return {"instance_id": "repo__fixture-1", "repo": "example/repo", "base_commit": "c" * 40,
            "problem_statement": "Fix addition.", "split": "development", "dataset": "fixture"}


class PublishedBaselineAdapterTests(unittest.TestCase):
    def test_live_execution_is_fail_closed_before_endpoint_access(self):
        with self.assertRaisesRegex(RuntimeError, "LIVE_PUBLISHED_BASELINE_EXECUTION_DISABLED"):
            validate_execution_mode(fixture=False)
        with self.assertRaisesRegex(RuntimeError, "LIVE_PUBLISHED_BASELINE_EXECUTION_DISABLED"):
            LocalTransport("http://127.0.0.1:8000/v1", model(), Mock(),
                           read_config()["parameters"], Path("unused.jsonl"))
        validate_execution_mode(fixture=False, dry_run=True)
        validate_execution_mode(fixture=True)
        self.assertFalse(read_config()["live_execution_supported"])

    def test_fixture_rejects_public_or_modified_repository_before_codegraph(self):
        with tempfile.TemporaryDirectory() as directory:
            tasks, _, checkout = create_fixture(Path(directory))
            validate_fixture_checkout(tasks[0], checkout)
            with self.assertRaisesRegex(ValueError, "benchmark repositories"):
                validate_fixture_checkout({**tasks[0], "repo": "public/repository"}, checkout)
            (checkout / "src" / "surprise.py").write_text("raise RuntimeError('must not execute')\n")
            with self.assertRaisesRegex(ValueError, "Unexpected untracked"):
                validate_fixture_checkout(tasks[0], checkout)
            (checkout / "src" / "surprise.py").unlink()
            (checkout / "src" / "mathops.py").write_text("import os\n")
            with self.assertRaisesRegex(ValueError, "differs from the built-in"):
                validate_fixture_checkout(tasks[0], checkout)

    def test_remote_or_credentialed_endpoints_rejected(self):
        for endpoint in ("https://api.openai.com/v1", "http://example.com/v1",
                         "http://127.0.0.1@evil.example/v1", "http://user:secret@localhost/v1",
                         "http://localhost/v1?api_key=x", "http://localhost/other"):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                validate_endpoint(endpoint)
        self.assertEqual(validate_endpoint("http://127.0.0.1:8000/v1/"), "http://127.0.0.1:8000/v1")

    def test_manifest_rejects_gold_hidden_tests_duplicates_and_main_tasks(self):
        for field in ("patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS", "hints_text"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_tasks([{**task(), field: "hidden"}])
        with self.assertRaises(ValueError):
            validate_tasks([task(), task()])
        with self.assertRaises(ValueError):
            validate_tasks([{**task(), "split": "test"}])
        with self.assertRaises(ValueError):
            validate_tasks([{**task(), "instance_id": "../outside"}])
        self.assertEqual(validate_tasks([task()]), [task()])

    def test_model_metadata_must_be_pinned(self):
        with self.assertRaises(ValueError):
            validate_model({**model(), "revision": "main"})
        with self.assertRaises(ValueError):
            validate_model({"id": model()["id"]})

    def make_transport(self, directory):
        return LocalTransport("http://127.0.0.1:8000/v1", model(), None,
                              read_config()["parameters"], Path(directory) / "trace.jsonl", fixture=True)

    @staticmethod
    def request(n=1):
        return {"model": model()["id"], "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 100, "temperature": 0.8, "n": n}

    def response(self, config, content="fixed"):
        return io.BytesIO(json.dumps({"model": model()["id"],
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": fixture_count(config["messages"]),
                              "completion_tokens": 2}}).encode())

    def test_serialized_samples_count_each_actual_prefill_and_are_labeled_tests(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = self.make_transport(directory)
            config = self.request(n=2)
            transport.opener = Mock()
            transport.opener.open.side_effect = [self.response(config, "one"), self.response(config, "two")]
            result = transport.request(config)
            self.assertEqual([x.message.content for x in result.choices], ["one", "two"])
            self.assertEqual(result.usage.prompt_tokens, 2 * fixture_count(config["messages"]))
            self.assertEqual(result.usage.completion_tokens, 4)
            payloads = [json.loads(call.args[0].data) for call in transport.opener.open.call_args_list]
            self.assertEqual([x["n"] for x in payloads], [1, 1])
            self.assertNotEqual(payloads[0]["seed"], payloads[1]["seed"])
            trace = [json.loads(line) for line in transport.trace.read_text().splitlines()]
            self.assertTrue(all(x["record_kind"] == "ADAPTER_TEST" for x in trace))

    def test_context_overflow_makes_no_model_request(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = self.make_transport(directory)
            transport.parameters = {**transport.parameters, "max_context_tokens": 5}
            transport.opener = Mock()
            with self.assertRaisesRegex(ValueError, "CONTEXT_OVERFLOW"):
                transport.request(self.request())
            transport.opener.open.assert_not_called()

    def test_retries_are_bounded_and_every_failed_attempt_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = self.make_transport(directory)
            transport.opener = Mock()
            transport.opener.open.side_effect = urllib.error.URLError("fixture unavailable")
            with self.assertRaises(urllib.error.URLError):
                transport.request(self.request())
            self.assertEqual(transport.opener.open.call_count, 3)
            self.assertEqual(len(transport.trace.read_text().splitlines()), 3)

    def test_invalid_request_is_not_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            transport = self.make_transport(directory)
            transport.opener = Mock()
            transport.opener.open.side_effect = urllib.error.HTTPError(transport.endpoint, 400, "invalid", {}, None)
            with self.assertRaises(urllib.error.HTTPError):
                transport.request(self.request())
            self.assertEqual(transport.opener.open.call_count, 1)

    def test_forged_usage_or_wrong_model_rejected(self):
        for field, value in (("model", "wrong/model"), ("usage", {"prompt_tokens": 999, "completion_tokens": 1})):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                transport = self.make_transport(directory)
                payload = json.loads(self.response(self.request()).read())
                payload[field] = value
                transport.opener = Mock()
                transport.opener.open.return_value = io.BytesIO(json.dumps(payload).encode())
                with self.assertRaises(ValueError):
                    transport.request(self.request())

    def test_graph_flag_is_the_only_arm_difference_in_upstream_stage_arguments(self):
        params = read_config()["parameters"]
        for stage in ("localize", "repair", "rerank"):
            on = stage_arguments(stage, "repograph_local", params, model()["id"])
            off = stage_arguments(stage, "agentless_host_local", params, model()["id"])
            self.assertEqual([x for x in on if x != "--repo_graph"], off)
            self.assertNotIn("--plausible", on)

    @unittest.skipUnless(os.environ.get("SCOPELOCK_PUBLISHED_WORK"),
                         "Set SCOPELOCK_PUBLISHED_WORK to prepared upstream source for the no-LLM integration test")
    def test_official_scaffold_end_to_end_with_fixed_responses_only(self):
        work = Path(os.environ["SCOPELOCK_PUBLISHED_WORK"]).resolve()
        with tempfile.TemporaryDirectory(prefix="scopelock-baseline-test-") as directory:
            directory = Path(directory)
            tasks, fixture_model, checkout = create_fixture(directory / "fixture")
            with fixture_server() as endpoint:
                args = SimpleNamespace(work_dir=work, output=directory / "records", python=None,
                                       fixture=True, dry_run=False, endpoint=endpoint)
                records = drive(args, tasks, fixture_model, checkout)
            self.assertEqual(len(records), 2)
            self.assertEqual({r["status"] for r in records}, {"ADAPTER_TEST_ONLY"})
            self.assertTrue(all(r["patch_nonempty"] for r in records))
            self.assertTrue(all(r["official_evaluation"] == "NOT_RUN" for r in records))
            for arm in read_config()["arms"]:
                folder = args.output / arm / tasks[0]["instance_id"]
                prediction = json.loads((folder / "all_preds.jsonl").read_text())
                patch = prediction["model_patch"]
                self.assertIn("+    return a + b", patch)
                subprocess.run(["git", "apply", "--check", "-"], input=patch, cwd=checkout,
                               text=True, check=True, capture_output=True)
                calls = []
                for path in folder.glob("inference_*.jsonl"):
                    calls += [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(len(calls), 13)  # 3 localization + 1 greedy + 9 sampled
                self.assertTrue(all(x["record_kind"] == "ADAPTER_TEST" for x in calls))
                self.assertTrue(all(x["status"] == "RETURNED" for x in calls))


if __name__ == "__main__":
    unittest.main()
