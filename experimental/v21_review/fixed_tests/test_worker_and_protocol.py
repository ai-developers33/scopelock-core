import json
import unittest
from unittest import mock
from scopelock.sandbox_runner import run_sandboxed_python_unit_test, _invoke_sandbox_payload
from scopelock.development_protocol import MODELS, TASK_IDS, ARMS, BUDGET, job_key

class WorkerAndProtocolTests(unittest.TestCase):
    def test_positive_and_negative_observations(self):
        self.assertEqual(run_sandboxed_python_unit_test("def f(x): return x+1", "assert f(2)==3"), (True, "PASS"))
        self.assertFalse(run_sandboxed_python_unit_test("def f(x): return x+1", "assert f(2)==4")[0])

    def test_unavailable_worker_cannot_pass(self):
        with mock.patch("scopelock.sandbox_runner.run_worker", side_effect=RuntimeError("unavailable")):
            ok, _, reason = _invoke_sandbox_payload({},1)
            self.assertFalse(ok)
            self.assertIn("Infrastructure error", reason)

    def test_malformed_result_cannot_pass(self):
        with mock.patch("scopelock.sandbox_runner.run_worker", return_value=(2,'__SCOPELOCK_SANDBOX_JSON__:{"ok":true}')):
            self.assertFalse(_invoke_sandbox_payload({},1)[0])

    def test_planned_jobs_are_unique_and_use_fixed_inputs(self):
        plan = {"digest": "test"}
        keys = [job_key(plan, m, {"dataset":d, "id":i}, a)
                for m in MODELS for d, ids in TASK_IDS.items() for i in ids for a in ARMS]
        self.assertEqual(len(set(keys)), 36)
        self.assertFalse(BUDGET["do_sample"])
        self.assertTrue(all(len(v)==40 for v in MODELS.values()))

if __name__ == "__main__":
    unittest.main()
