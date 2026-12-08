"""Pure data/analysis regressions; no model or candidate code is executed."""
import copy
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from scopelock_map.real_benchmarks import (canonical_digest, clustered_mean,
    compute_edit_fidelity_metrics, functional_evaluation_status, load_generation_tasks,
    analyze_pilot, original_group_id)

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("prepare_map_public_tasks", ROOT / "scripts/prepare_public_tasks.py")
prepare_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prepare_module)


def protocol_and_records():
    tasks = [{"task_id": f"task{i}", "group_id": hashlib.sha256(f"program{i}".encode()).hexdigest(),
              "dataset": "unit-test-fixture", "task_sha256": hashlib.sha256(f"task{i}".encode()).hexdigest()}
             for i in range(2)]
    protocol = {"phase": "development_generation_pilot", "seed": 0, "main_campaign_enabled": False, "frozen": True,
                "tasks": tasks, "methods": ["full_regeneration", "likelihood_localized"],
                "model": {"id": "test/model", "revision": "a" * 40, "tokenizer_revision": "b" * 40},
                "source_sha256": "c" * 64, "data_manifest_sha256": "d" * 64}
    protocol["protocol_sha256"] = canonical_digest(protocol)
    protocol["run_id"] = "map-pilot-" + protocol["protocol_sha256"][:20]
    rows = []
    for task in tasks:
        for method in protocol["methods"]:
            rows.append({"task_id": task["task_id"], "group_id": task["group_id"],
                         "task_sha256": task["task_sha256"], "model_id": "test/model", "method": method,
                         "dataset": task["dataset"], "seed": 0, "phase": protocol["phase"],
                         "model_revision": "a" * 40, "tokenizer_revision": "b" * 40,
                         "source_sha256": "c" * 64, "run_id": protocol["run_id"],
                         "protocol_sha256": protocol["protocol_sha256"], "execution_id": "unit-fixture-env",
                         "evidence_kind": "live_model_generation", "status": "completed", "accepted": True,
                         "functional_status": "NOT_RUN_REQUIRES_SANDBOX", "functional_success": None,
                         "generated_tokens": 10, "end_to_end_seconds": 1.0})
    return protocol, rows


class PublicDataAndStatisticsTests(unittest.TestCase):
    def test_selected_public_inputs_are_pinned_disjoint_and_have_no_oracles(self):
        manifest = json.loads((ROOT / "protocols/public_data_manifest.json").read_text())
        tasks = load_generation_tasks(ROOT / "data/generation_tasks.jsonl", manifest)
        self.assertEqual(len(tasks), 6)
        self.assertEqual(len({t["group_id"] for t in tasks}), 6)
        self.assertEqual(manifest["counts"]["instruction_views"], 374)
        self.assertEqual(manifest["counts"]["normalized_original_groups"], 268)
        self.assertEqual(manifest["counts"]["benchmark_rows"], 269)
        self.assertEqual({s["dataset_card_license"] for s in manifest["datasets"].values()}, {"MIT"})
        can = manifest["datasets"]["canitedit"]
        self.assertEqual(can["license"], "UNRESOLVED_MIT_CARD_VS_REPOSITORY_RESTRICTION")
        self.assertEqual(can["upstream_repository_license"]["git_blob_sha"], "c827601fe9f28f450bc99f425bf950e6b754f48a")
        self.assertIn("no training or fine-tuning", can["pilot_usage"])
        self.assertEqual(manifest["datasets"]["humanevalfix"]["license"], "MIT")
        groups = {}
        for row in manifest["split_assignments"]:
            groups.setdefault(row["group_id"], set()).add(row["split_reservation"])
        self.assertTrue(all(len(splits) == 1 for splits in groups.values()))
        self.assertTrue(all(groups[t["group_id"]] == {"development"} for t in tasks))
        self.assertTrue(all(not ({"test_harness", "reference_source", "gold_after_code"} & t.keys()) for t in tasks))
        self.assertTrue(all(len(s["revision"]) == 40 and all(len(h) == 64 for h in s["files"].values())
                            for s in manifest["datasets"].values()))

    def test_task_mutation_or_extra_gold_field_rejected_even_with_file_hash_updated(self):
        manifest = json.loads((ROOT / "protocols/public_data_manifest.json").read_text())
        rows = load_generation_tasks(ROOT / "data/generation_tasks.jsonl", manifest)
        for change in (lambda r: r.update(instruction="changed"), lambda r: r.update(reference_source="gold")):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
                altered = copy.deepcopy(rows)
                change(altered[0])
                content = ("\n".join(json.dumps(r) for r in altered) + "\n").encode()
                path = Path(directory) / "tasks.jsonl"
                path.write_bytes(content)
                new_manifest = copy.deepcopy(manifest)
                new_manifest["files"]["generation_tasks.jsonl"]["sha256"] = hashlib.sha256(content).hexdigest()
                new_manifest["manifest_sha256"] = canonical_digest({k: v for k, v in new_manifest.items() if k != "manifest_sha256"})
                with self.assertRaises(ValueError):
                    load_generation_tasks(path, new_manifest)

    def test_immutable_cache_rejects_corruption_without_network(self):
        source = prepare_module.SOURCES["canitedit"]
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            prepare_module.asset_path(source, "README.md", cache).write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                prepare_module.get_asset(source, "README.md", cache, True)
            with self.assertRaises(FileNotFoundError):
                prepare_module.get_asset(source, "data/test-00000-of-00001.parquet", cache, True)

    def test_normalized_same_input_views_share_group(self):
        self.assertEqual(original_group_id("def f():\r\n    return 1\r\n"),
                         original_group_id("def f():\n    return 1\n\n"))
        self.assertNotEqual(original_group_id("def f():\n    return 1\n"),
                            original_group_id("def f():\n    return 2\n"))

    def test_no_executable_functional_success_is_available(self):
        result = functional_evaluation_status()
        self.assertEqual(result["functional_status"], "NOT_RUN_REQUIRES_SANDBOX")
        self.assertIsNone(result["functional_success"])

    def test_invalid_candidate_has_null_drift_and_preserves_known_denominator(self):
        before = "def f(x):\n    return x - 1\n\ndef g(y):\n    return y * 2\n"
        reference = before.replace("x - 1", "x + 1")
        invalid = compute_edit_fidelity_metrics(before, reference, "def invalid(:\n")
        self.assertEqual(invalid["candidate_parse_status"], "VIOLATED")
        self.assertEqual(invalid["gold_untouched_units"], 1)
        self.assertIsNone(invalid["reference_untouched_unit_mutation_rate"])
        self.assertIsNone(invalid["reference_relative_excess"])
        self.assertEqual(invalid["semantic_preservation_status"], "UNKNOWN")
        exact = compute_edit_fidelity_metrics(before, reference, reference)
        self.assertEqual(exact["reference_relative_excess"], 0.0)
        unchanged = compute_edit_fidelity_metrics(before, reference, before)
        self.assertLess(unchanged["reference_relative_excess"], 0.0)
        self.assertIsNone(unchanged["functional_success"])

    def test_complete_generation_grid_has_no_functional_metrics_or_small_sample_ci(self):
        protocol, rows = protocol_and_records()
        summary = analyze_pilot(rows, protocol)
        self.assertEqual(summary["record_count"], 4)
        self.assertIsNone(summary["pass_at_1"])
        self.assertIsNone(summary["functional_success"])
        for method in summary["methods"].values():
            self.assertEqual(method["method_acceptance_rate"]["mean"], 1.0)
            self.assertIsNone(method["method_acceptance_rate"]["ci95"])
            self.assertIsNone(method["syntax_valid_rate"])
        self.assertIsNone(summary["paired_generation_comparisons"][0]["p_value"])

    def test_duplicate_incomplete_or_unregistered_grid_rejected(self):
        protocol, rows = protocol_and_records()
        for variant in (rows[:-1], rows + [rows[0]], rows + [{**rows[0], "task_id": "extra"}]):
            with self.subTest(size=len(variant)), self.assertRaises(ValueError):
                analyze_pilot(variant, protocol)

    def test_identity_forgery_fake_success_and_test_controls_rejected(self):
        protocol, rows = protocol_and_records()
        corruptions = {"source_sha256": "0" * 64, "protocol_sha256": "0" * 64,
                       "task_sha256": "0" * 64, "model_revision": "0" * 40,
                       "tokenizer_revision": "0" * 40, "group_id": "0" * 64,
                       "run_id": "different", "dataset": "wrong-dataset", "seed": 42,
                       "phase": "main_campaign", "functional_success": True,
                       "evidence_kind": "unit_control", "execution_id": "different"}
        for field, value in corruptions.items():
            with self.subTest(field=field):
                changed = copy.deepcopy(rows)
                changed[0][field] = value
                with self.assertRaises(ValueError):
                    analyze_pilot(changed, protocol)

    def test_failed_and_interrupted_attempts_remain_in_acceptance_denominator(self):
        protocol, rows = protocol_and_records()
        for status in ("failed", "interrupted", "abstained", "timeout", "invalid"):
            changed = copy.deepcopy(rows)
            changed[0].update(status=status, accepted=False)
            summary = analyze_pilot(changed, protocol)
            method = summary["methods"]["full_regeneration"]
            self.assertEqual(method["planned_attempts"], 2)
            self.assertEqual(method["method_acceptance_rate"]["mean"], .5)
            self.assertIsNone(summary["pass_at_1"])

    def test_repeated_views_are_averaged_within_program_before_between_programs(self):
        result = clustered_mean([1, 1, 0], ["same", "same", "other"])
        self.assertEqual(result["program_groups"], 2)
        self.assertEqual(result["observations"], 3)
        self.assertEqual(result["mean"], .5)


if __name__ == "__main__":
    unittest.main()
