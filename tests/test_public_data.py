"""Public-data integrity and leakage regressions, with small local fixtures."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scopelock.experiments.public_data import (
    _query_rows, deduplicate, deterministic_split, fetch_source, load_evaluator_row,
    model_view, prepare_codeeditorbench, program_fingerprint, threshold_edit,
    validate_terraform_fixture, evaluate_terraform_edit,
)


class PublicDataTests(unittest.TestCase):
    def test_model_allowlist_never_includes_evaluator_or_future_secret_field(self):
        task = {"task_id": "t", "original_source": "x=1", "instruction": "edit", "gold_source": "SECRET",
                "private_tests_input": "SECRET", "unanticipated_gold_field": "SECRET", "oracle_ref": "SECRET"}
        self.assertEqual(model_view(task), {"task_id": "t", "original_source": "x=1", "instruction": "edit"})

    def test_duplicate_rows_retained_and_program_split_is_stable(self):
        tasks = [{"task_id": name, "dataset": "d", "domain": "python", "original_source": "x=1",
                  "instruction": "edit", "group_id": "same", "split": "test"} for name in ["b", "a"]]
        audit = deduplicate(tasks)
        self.assertEqual(audit["unique_task_inputs"], 1)
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0]["canonical_task_id"], "a")
        self.assertEqual(deterministic_split("same"), deterministic_split("same"))
        self.assertEqual(program_fingerprint("x=1 # comment", "python"), program_fingerprint("x = 1", "python"))
        tasks[0]["split"] = "development"
        self.assertEqual(deduplicate(tasks)["cross_split_program_groups"], ["same"])

    def test_cached_source_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td); path = cache / "sample.jsonl"; path.write_text("good")
            sources = {"sample": {"path": "sample.jsonl", "revision": "a" * 40,
                                   "sha256": hashlib.sha256(b"good").hexdigest()}}
            self.assertEqual(fetch_source("sample", cache, sources), path)
            path.write_text("evil")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                fetch_source("sample", cache, sources)

    def test_private_tests_stay_behind_verified_native_row_handle(self):
        row = {"idx": 1, "code_language": "python3", "incorrect_solutions": "def f(x):\n return x\n",
               "solutions": "SECRET_GOLD", "public_tests_input": "1", "public_tests_output": "2",
               "private_tests_input": ["SECRET_INPUT"], "private_tests_output": ["SECRET_OUTPUT"]}
        with tempfile.TemporaryDirectory() as td:
            cache = Path(td); path = cache / "code_debug_plus.jsonl"
            path.write_text(json.dumps(row) + "\n")
            tasks, handles, counts = prepare_codeeditorbench(path, "code_debug_plus")
            self.assertNotIn("SECRET", json.dumps(tasks))
            self.assertEqual(counts["native_rows"], 1)
            sources = {"code_debug_plus": {"path": path.name, "revision": "b" * 40,
                                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
            handle = handles[tasks[0]["task_id"]]
            self.assertEqual(load_evaluator_row(handle, cache, sources)["solutions"], "SECRET_GOLD")
            bad = {**handle, "row_sha256": "0" * 64}
            with self.assertRaisesRegex(ValueError, "row digest"):
                load_evaluator_row(bad, cache, sources)

    def test_sql_mutation_ignores_quoted_and_fractional_literals(self):
        query = "SELECT 'x > 2' FROM t /* y > 8 */ WHERE a >= 3 AND b > 1.5"
        before, instruction = threshold_edit(query)
        self.assertIn("a >= 4", before)
        self.assertIn("'x > 2'", before)
        self.assertIn("b > 1.5", before)
        self.assertIn("4 to 3", instruction)
        self.assertIsNone(threshold_edit("SELECT 1 FROM t WHERE a > 1.5"))

    def test_sql_controls_read_only_and_output_sensitive(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "db.sqlite"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE t(a INTEGER)")
            db.executemany("INSERT INTO t VALUES (?)", [(3,), (4,), (5,)])
            db.commit(); db.close()
            self.assertNotEqual(_query_rows(path, "SELECT a FROM t WHERE a > 3"),
                                _query_rows(path, "SELECT a FROM t WHERE a > 4"))
            with self.assertRaises(sqlite3.DatabaseError):
                _query_rows(path, "DELETE FROM t")

    def test_terraform_rejects_provider_and_provisioner_without_running_cli(self):
        for source in ['provider "aws" {}', 'resource "aws_instance" "x" {}',
                       'resource "terraform_data" "x" { provisioner "local-exec" { command = "echo x" } }']:
            with self.assertRaises(ValueError):
                validate_terraform_fixture(source, "/no/such/terraform")

    def test_parsed_terraform_preservation_keeps_boolean_and_numeric_types_distinct(self):
        original = 'resource "terraform_data" "a" { input = "old" }\nresource "terraform_data" "b" { input = true }\n'
        candidate = original.replace('"old"', '"new"').replace('true', '1')
        fixture = {'target_unit': 'terraform_data.a', 'target_input': 'new'}
        with patch('scopelock.experiments.public_data.validate_terraform_fixture', return_value={'valid': True}):
            result = evaluate_terraform_edit(original, candidate, fixture, 'mocked-cli')
        self.assertTrue(result['target_pass'])
        self.assertFalse(result['preservation_pass'])
        self.assertFalse(result['joint_success'])


if __name__ == "__main__":
    unittest.main()
