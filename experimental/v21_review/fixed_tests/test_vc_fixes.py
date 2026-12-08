"""Focused regressions from independent V2.1 arithmetic/typing counterexamples.

Run from v21-review with:
  PYTHONPATH=revised .venv/bin/python -m unittest discover -s fixed_tests -p test_vc_fixes.py -v
These tests do not turn a finite regression suite into a soundness proof.
"""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scopelock.trusted_vc import compile_and_prove_trusted_python_cut_vc
from scopelock.rvc_prover import compile_and_discharge_python_cut_rvc
from scopelock.semantic_cut import SemanticCutSolution, solve_relational_semantic_cut
from scopelock.pdg import extract_pdg

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("vc_independent_audit", ROOT / "probes/vc_audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
BACKENDS = ("force_symbolic", "force_z3")


def vc(original, edited, backend="force_symbolic"):
    return compile_and_prove_trusted_python_cut_vc(original, edited, "producer", "consumer", backend)


def module(body, consumer="def consumer():\n    return producer(2)\n", prefix=""):
    return prefix + body + consumer


class VCSoundnessRegressions(unittest.TestCase):
    def test_all_five_original_false_proofs_are_blocked_in_both_backends(self):
        for case in audit.CASES:
            if case["role"] != "soundness_counterexample":
                continue
            self.assertNotEqual(audit.observation_key(audit.observe(case["original"])),
                                audit.observation_key(audit.observe(case["edited"])))
            for backend in BACKENDS:
                with self.subTest(case=case["id"], backend=backend):
                    result = vc(case["original"], case["edited"], backend)
                    self.assertEqual(result.status, "UNKNOWN")
                    wrapped = compile_and_discharge_python_cut_rvc(
                        case["original"], case["edited"], "producer", "consumer", case["legacy_arity"], backend)
                    self.assertNotIn(wrapped.status, {"PROVED", "TESTED"})

    def test_all_five_positive_controls_remain_provable(self):
        for case in audit.CASES:
            if case["role"] != "equivalence_control":
                continue
            for backend in BACKENDS:
                with self.subTest(case=case["id"], backend=backend):
                    result = vc(case["original"], case["edited"], backend)
                    self.assertEqual(result.status, "PROVED", result)
                    self.assertIn("exact-int", result.proved_scope)
                    self.assertIn("outside this result", result.proved_scope)

    def test_all_three_rejection_controls_never_prove(self):
        for case in audit.CASES:
            if case["role"] != "rejection_control":
                continue
            for backend in BACKENDS:
                with self.subTest(case=case["id"], backend=backend):
                    self.assertNotEqual(vc(case["original"], case["edited"], backend).status, "PROVED")

    def test_unknown_parameter_domain_is_not_inferred_from_annotation(self):
        original = module("def producer(x: int):\n    return x + 0\n",
                          "def consumer(value: int):\n    return producer(value)\n")
        edited = original.replace("return x + 0", "return x")
        for backend in BACKENDS:
            result = vc(original, edited, backend)
            self.assertEqual(result.proof_engine, "argument_domain_not_established")
            wrapped = compile_and_discharge_python_cut_rvc(original, edited, "producer", "consumer", 1, backend)
            self.assertEqual(wrapped.status, "UNKNOWN")

    def test_every_call_is_checked_not_just_one_arity_projection(self):
        original = module("def producer(x: int):\n    return x + 0\n",
                          "def consumer():\n    first = producer(2)\n    return producer(True)\n")
        edited = original.replace("return x + 0", "return x")
        for backend in BACKENDS:
            self.assertEqual(vc(original, edited, backend).status, "UNKNOWN")

    def test_changed_actual_argument_global_is_not_hidden_by_same_shape(self):
        original = module("def producer(x: int):\n    return x\n",
                          "def consumer():\n    return producer(A)\n", "A = 2\n")
        edited = original.replace("A = 2", "A = 3")
        for backend in BACKENDS:
            self.assertEqual(vc(original, edited, backend).status, "UNKNOWN")

    def test_unsupported_unrelated_default_blocks_module_proof(self):
        original = module("def producer(x: int):\n    return x\n")
        edited = "def unrelated(x=LATER):\n    return x\nLATER = 2\n" + original
        self.assertEqual(vc(original, edited).status, "UNKNOWN")

    def test_unknown_bare_top_level_name_is_not_treated_as_inert(self):
        original = module("def producer(x: int):\n    return x\n")
        edited = "A = MISSING\n" + original
        self.assertEqual(vc(original, edited).status, "UNKNOWN")

    def test_frozen_consumer_is_required(self):
        original = module("def producer(x: int):\n    return x\n")
        edited = original.replace("producer(2)", "producer(3)")
        self.assertEqual(vc(original, edited).status, "UNKNOWN")

    def test_missing_call_does_not_invent_an_argument_projection(self):
        artifact = module("def producer(x: int):\n    return x\n", "def consumer():\n    return 1\n")
        self.assertEqual(vc(artifact, artifact).status, "UNKNOWN")

    def test_nested_scope_with_shadowed_global_is_unknown(self):
        artifact = module("def producer(x: int):\n    return x\n",
                          "def consumer():\n    def nested(A):\n        return producer(A)\n    return nested(True)\n", "A = 3\n")
        self.assertEqual(vc(artifact, artifact).status, "UNKNOWN")

    def test_literal_boolean_default_preserves_sort(self):
        original = module("def producer(x=True):\n    return x\n", "def consumer():\n    return producer()\n")
        edited = original.replace("return x", "return 1")
        for backend in BACKENDS:
            self.assertEqual(vc(original, edited, backend).proof_engine, "return_sort_mismatch")

    def test_unreachable_local_annotation_establishes_lexical_binding(self):
        original = module("def producer(x: int):\n    return abs(x)\n")
        edited = original.replace("return abs(x)", "return abs(x)\n    abs: int")
        self.assertEqual(vc(original, edited).status, "UNKNOWN")

    def test_keyword_call_and_negative_literal_default_positive(self):
        original = module("def producer(x: int=-3, *, y=2):\n    return x + y\n",
                          "def consumer():\n    return producer(y=4)\n")
        edited = original.replace("return x + y", "return y + x")
        for backend in BACKENDS:
            result = vc(original, edited, backend)
            self.assertEqual(result.status, "PROVED", result)

    def test_actual_global_constant_int_positive(self):
        original = module("def producer(x: int):\n    return x + 1\n",
                          "def consumer():\n    return producer(A)\n", "A = 1 + 2\n")
        edited = original.replace("return x + 1", "return 1 + x")
        for backend in BACKENDS:
            self.assertEqual(vc(original, edited, backend).status, "PROVED")

    def test_invalid_python_binding_is_rejected_before_vc(self):
        original = module("def producer(x: int):\n    return x\n")
        edited = original.replace("producer(x: int)", "producer(x, x)")
        self.assertEqual(vc(original, edited).proof_engine, "syntax_error")

    def test_rvc_serializes_precise_proved_scope(self):
        artifact = module("def producer(x: int):\n    return x + 1\n")
        result = compile_and_discharge_python_cut_rvc(artifact, artifact, "producer", "consumer", 1)
        self.assertEqual(result.status, "PROVED")
        self.assertEqual(result.to_dict()["proved_scope"], result.proved_scope)
        self.assertIn("ZeroDivisionError", result.proved_scope)


class SemanticCutUnknownRegressions(unittest.TestCase):
    def test_timeout_is_unknown_and_not_protected_conflict_or_feasible(self):
        graph = extract_pdg(module("def producer(x: int):\n    return x\n"), "python")
        evidence = SimpleNamespace(is_feasible=False, certification_status="UNKNOWN_SOLVER",
                                   protected_sinks=("consumer",), infeasibility_reason="solver_status=1: time limit")
        with patch("scopelock.semantic_cut.solve_minimum_cost_region", return_value=(set(), {}, evidence)):
            result = solve_relational_semantic_cut(graph, {"producer"}, "edit producer")
        self.assertEqual(result.status, "UNKNOWN_SOLVER")
        self.assertFalse(result.is_feasible)
        self.assertIn("time limit", result.infeasibility_reason)

    def test_only_explicit_success_statuses_are_feasible(self):
        for status in ("UNKNOWN_SOLVER", "UNKNOWN", "INFEASIBLE_PROTECTED_CONFLICT", "FEASIBLE_CUT", "CERTIFIED_OPTIMAL_CUT"):
            result = SemanticCutSolution(set(), set(), set(), {}, (), (), "unit_count", 0, 0, 0, status)
            self.assertEqual(result.is_feasible, status in {"FEASIBLE_CUT", "CERTIFIED_OPTIMAL_CUT"})


if __name__ == "__main__":
    unittest.main()
