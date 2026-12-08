"""Benign helper regressions; no supplied/public/candidate program is executed."""
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def load_helper(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "revised/scopelock" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


provenance = load_helper("dataset_provenance")
stats = load_helper("stats_analysis")


class ProvenanceFixes(unittest.TestCase):
    def test_exact_download_checksums(self):
        for repo in provenance.DATASET_FILES:
            evidence = ROOT / "results/provenance_http" / ("datasets_" + repo.replace("/", "__") + "_parquet.body")
            provenance.validate_data_bytes(repo, evidence.read_bytes())

    def test_corrupt_download_rejected(self):
        for repo in provenance.DATASET_FILES:
            with self.assertRaises(ValueError):
                provenance.validate_data_bytes(repo, b"corrupt data")

    def test_network_failure_does_not_fallback(self):
        with tempfile.TemporaryDirectory() as cache, patch.object(provenance.urllib.request, "urlopen", side_effect=OSError("offline")) as request:
            with self.assertRaises(OSError):
                provenance.pinned_dataset_path("nuprl/CanItEdit", cache)
            self.assertEqual(request.call_count, 1)
            self.assertIn(provenance.DATASET_FILES["nuprl/CanItEdit"]["revision"], request.call_args.args[0])

    def test_corrupt_cache_is_not_silently_replaced(self):
        repo = "nuprl/CanItEdit"
        with tempfile.TemporaryDirectory() as cache, patch.object(provenance.urllib.request, "urlopen") as request:
            path = Path(cache) / (repo.replace("/", "__") + "__" + provenance.DATASET_FILES[repo]["revision"] + ".parquet")
            path.write_bytes(b"bad cache")
            with self.assertRaises(ValueError):
                provenance.pinned_dataset_path(repo, cache)
            request.assert_not_called()

    def test_whitespace_group_and_split_invariant(self):
        a = provenance.source_group_id("def f(x):\n return x + 1\n")
        b = provenance.source_group_id("def f(x):\n    return x+1\n\n")
        self.assertEqual(a, b)
        self.assertEqual(provenance.split_for_group(a), provenance.split_for_group(b))

    def test_instruction_identity_has_unambiguous_boundaries(self):
        self.assertNotEqual(provenance.task_input_sha256("ab", "c"), provenance.task_input_sha256("a", "bc"))

    def test_group_cross_split_rejected(self):
        tasks = [SimpleNamespace(task_id="a", split="dev", metadata={"group_id": "g", "input_sha256": "a"}),
                 SimpleNamespace(task_id="b", split="eval", metadata={"group_id": "g", "input_sha256": "b"})]
        with self.assertRaises(ValueError):
            provenance.validate_group_separation(tasks)

    def test_duplicate_input_rejected(self):
        tasks = [SimpleNamespace(task_id=str(i), split="dev", metadata={"group_id": "g", "input_sha256": "same"}) for i in range(2)]
        with self.assertRaises(ValueError):
            provenance.validate_group_separation(tasks)


def record(task="t1", method="baseline", **overrides):
    row = {"config_sha256": "config", "dataset": "public-test-fixture", "dataset_revision": "dataset-sha",
           "model_id": "model", "model_revision": "model-sha", "domain": "python", "split": "eval",
           "task_id": task, "group_id": task, "method": method, "status": "COMPLETED", "functional_pass": 0,
           "generated_tokens": 10, "latency_ms": 20}
    row.update(overrides)
    return row


class StatisticalFixes(unittest.TestCase):
    def test_empty_interval_is_not_fabricated(self):
        with self.assertRaises(ValueError):
            stats.bootstrap_ci_mean([])

    def test_duplicate_terminal_record_rejected(self):
        row = record()
        with self.assertRaises(ValueError):
            stats.summarize_experiment_records([row, row])

    def test_mixed_config_rejected(self):
        with self.assertRaises(ValueError):
            stats.summarize_experiment_records([record(), record("t2", config_sha256="other")])

    def test_mixed_model_revision_rejected(self):
        with self.assertRaises(ValueError):
            stats.summarize_experiment_records([record(), record("t2", model_revision="other")])

    def test_missing_expected_job_rejected(self):
        with self.assertRaises(ValueError):
            stats.summarize_experiment_records([record()], expected_jobs=[record(), record("t2")])

    def test_failure_cannot_claim_functional_pass(self):
        with self.assertRaises(ValueError):
            stats.summarize_experiment_records([record(status="TIMEOUT", functional_pass=1)])

    def test_unpaired_observed_checkpoint_does_not_get_p_value(self):
        result = stats.summarize_experiment_records([record(), record(method="9_ScopeLock_V2"), record("t2", method="9_ScopeLock_V2")])
        baseline = next(v for v in result.values() if v["method"] == "baseline")
        self.assertEqual(baseline["paired_inference_status"], "BLOCKED_INCOMPLETE_PAIRS")
        self.assertNotIn("functional_mcnemar_p_raw", baseline)
        self.assertEqual(baseline["n_pairs"], 1)

    def test_complete_pairs_use_functional_not_certificate_test(self):
        rows = [record(t, m, functional_pass=int(m == "9_ScopeLock_V2")) for t in ["t1", "t2"] for m in ["baseline", "9_ScopeLock_V2"]]
        result = stats.summarize_experiment_records(rows, expected_jobs=rows)
        baseline = next(v for v in result.values() if v["method"] == "baseline")
        self.assertEqual(baseline["n_pairs"], 2)
        self.assertIn("functional_mcnemar_p_holm", baseline)
        self.assertFalse(any("mcnemar_cert" in key for key in baseline))

    def test_models_are_separate_strata(self):
        rows = [record(), record(model_id="other-model")]
        result = stats.summarize_experiment_records(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual({v["n_runs"] for v in result.values()}, {1})
        self.assertTrue(all(v["functional_pass_ci95_pct"] == [None, None] for v in result.values()))

    def test_clustered_rows_do_not_get_independent_task_test(self):
        rows = [record(t, m, group_id="shared-family") for t in ["t1", "t2"] for m in ["baseline", "9_ScopeLock_V2"]]
        result = stats.summarize_experiment_records(rows, expected_jobs=rows)
        baseline = next(v for v in result.values() if v["method"] == "baseline")
        self.assertEqual(baseline["paired_inference_status"], "CLUSTER_CI_ONLY_NO_INDEPENDENT_TASK_TEST")
        self.assertNotIn("functional_mcnemar_p_raw", baseline)


if __name__ == "__main__":
    unittest.main()
