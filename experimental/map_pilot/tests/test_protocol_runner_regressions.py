"""Integrity and failure-accounting checks using inert engine fixtures, not LLM runs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from scopelock_map.pilot import read_records, row_base, run_grid
from scopelock_map.protocol import digest, freeze_protocol, validate_frozen, validate_records


def fixture():
    tasks = [{"task_id": f"t{i}", "group_id": f"g{i}", "dataset": "unit_control", "benchmark": "unit_control",
              "task_sha256": str(i)*64, "split": "development", "domain": "python",
              "original_source": "def f():\n    return 0\n", "instruction": "unit control"} for i in range(6)]
    for t in tasks: t["task_sha256"] = digest({k: v for k, v in t.items() if k != "task_sha256"})
    template = {"phase": "development_generation_pilot", "main_campaign_enabled": False,
                "methods": ["full_regeneration", "preservation_prompt", "schema_full", "likelihood_localized"],
                "functional_evaluation": "NOT_RUN_REQUIRES_SANDBOX", "do_sample": False, "seed": 0, "device": "cuda",
                "model": {"id": "unit-control-model", "revision": "a"*40, "tokenizer_revision": "b"*40,
                          "trust_remote_code": False, "quantization": "nf4_double_fp16"},
                "tasks": [{k: t[k] for k in ("task_id", "group_id", "dataset", "task_sha256")} for t in tasks],
                "method_order_by_task": {t["task_id"]: ["full_regeneration", "preservation_prompt", "schema_full", "likelihood_localized"] for t in tasks},
                "budgets": {"max_total_new_tokens": 20, "max_new_tokens": 20, "max_context_tokens": 100,
                            "max_generations": 1, "generation_timeout_seconds": 10, "compiler_timeout_seconds": 5},
                "lambda_penalty": .85}
    source = {"source_sha256": "c"*64}
    review = {"decision": "PASS_FOR_GENERATION_PILOT", "blocking_findings": [],
              "source_sha256": source["source_sha256"], "template_sha256": digest(template)}
    protocol = freeze_protocol(template, tasks, review, source, "d"*64)
    return tasks, template, source, review, protocol


class InertEngine:
    def __init__(self, error=False): self.calls = 0; self.error = error
    def run_method(self, **kwargs):
        self.calls += 1
        if self.error: raise RuntimeError("controlled fixture failure")
        return {"status": "completed", "accepted": True, "edited_source": kwargs["orig_source"], "calls": [],
                "active_units": [], "total_units": 1, "generated_tokens": 0}


class TestProtocolRunner(unittest.TestCase):
    def test_code_change_invalidates_review(self):
        tasks, template, source, review, protocol = fixture()
        validate_frozen(protocol, template, tasks, review, source, "d"*64)
        with self.assertRaises(ValueError):
            validate_frozen(protocol, template, tasks, review, {"source_sha256": "e"*64}, "d"*64)

    def test_main_phase_and_oracle_injection_rejected(self):
        tasks, template, source, review, _ = fixture()
        tasks[0]["gold_source"] = "answer"
        with self.assertRaises(ValueError): freeze_protocol(template, tasks, review, source, "d"*64)
        tasks, template, source, review, _ = fixture()
        template["main_campaign_enabled"] = True
        with self.assertRaises(ValueError): freeze_protocol(template, tasks, review, source, "d"*64)

    def test_failure_records_complete_and_resume_does_not_retry(self):
        tasks, _, _, _, protocol = fixture()
        engine = InertEngine(error=True)
        with tempfile.TemporaryDirectory() as folder:
            rows = run_grid(engine, tasks, protocol, folder, "unit-environment", evidence_kind="unit_control")
            self.assertEqual(len(rows), 24)
            self.assertTrue(all(r["status"] == "failed" and r["functional_success"] is None for r in rows))
            run_grid(engine, tasks, protocol, folder, "unit-environment", evidence_kind="unit_control")
            self.assertEqual(engine.calls, 24)
            with self.assertRaises(ValueError):
                run_grid(engine, tasks, protocol, folder, "changed-environment", evidence_kind="unit_control")

    def test_duplicate_missing_tampered_and_false_success_rejected(self):
        tasks, _, _, _, protocol = fixture()
        with tempfile.TemporaryDirectory() as folder:
            rows = run_grid(InertEngine(), tasks, protocol, folder, "unit-environment", evidence_kind="unit_control")
            with self.assertRaises(ValueError): validate_records(rows + [rows[0]], protocol)
            with self.assertRaises(ValueError): validate_records(rows[:-1], protocol, complete=True)
            wrong = copy.deepcopy(rows); wrong[0]["functional_success"] = True
            with self.assertRaises(ValueError): validate_records(wrong, protocol)
            path = Path(folder) / rows[0]["artifact_file"]
            path.write_text("{}")
            with self.assertRaises(ValueError): read_records(Path(folder)/"records.jsonl", protocol)

    def test_interrupted_attempt_is_terminal_without_generation(self):
        tasks, _, _, _, protocol = fixture()
        engine = InertEngine()
        with tempfile.TemporaryDirectory() as folder:
            row = row_base(protocol, tasks[0], protocol["methods"][0], "unit-environment")
            name = digest([row["model_id"], row["task_id"], row["method"]])[:32]
            path = Path(folder)/"pending"/(name+".json")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(row, evidence_kind="unit_control")))
            rows = run_grid(engine, tasks, protocol, folder, "unit-environment", evidence_kind="unit_control")
            self.assertEqual(engine.calls, 23)
            self.assertEqual(rows[0]["status"], "interrupted")
            self.assertIsNone(rows[0]["generated_tokens"])


if __name__ == "__main__": unittest.main()
