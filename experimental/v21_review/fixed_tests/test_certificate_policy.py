"""Static-only public API smoke tests; no candidate function is executed.

Run: PYTHONPATH=revised .venv/bin/python -m unittest discover -s fixed_tests
"""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from scopelock.adaptive_closure import run_cegar_adaptive_edit
from scopelock.certificates import build_certificate, IndependentCertificateVerifier
from scopelock.constrained_decoder import assemble_spliced_artifact, UnsupportedDecoding


ORIGINAL = "def target(x: int) -> int:\n    return x + 1\n\ndef stable(x: int) -> int:\n    return x * 2\n"
EDITED = ORIGINAL.replace("x + 1", "x + 2")
WRONG = ORIGINAL.replace("x + 1", "x + 999")
PROMPT = "Update target to return x + 2. Keep stable unchanged."


def expected_policy():
    return {"schema_version": "scopelock.policy.v1", "domain": "python",
            "original_artifact_digest": hashlib.sha256(ORIGINAL.encode()).hexdigest(),
            "mandatory_edit_seeds": ["target"], "allowed_editable_units": ["target"],
            "protected_units": ["stable"], "objective_name": "source_tokens",
            "interface_mutating_seeds": [], "forced_propagations": [], "refuted_cut_modes": [],
            "allow_level_b_alternatives": True, "task_contract_id": "static-authored-fixture-v1"}


def oracle(text):
    return text == EDITED, "Exact authored fixture; no execution"


class CertificatePolicySmoke(unittest.TestCase):
    def setUp(self):
        for target in ("scopelock.semantic_contracts.run_sandboxed_differential_batch",
                       "scopelock.rvc_prover.run_sandboxed_differential_batch"):
            patcher = patch(target, side_effect=AssertionError("Candidate execution forbidden in this test"))
            patcher.start()
            self.addCleanup(patcher.stop)

    def generate(self, task_oracle=oracle):
        result = run_cegar_adaptive_edit(ORIGINAL, "python", PROMPT, lambda *args: (EDITED, 1),
                                        expected_policy=expected_policy(), task_oracle=task_oracle,
                                        max_total_iterations=1, prover_backend="force_z3")
        certificate = build_certificate(ORIGINAL, PROMPT, "python", result,
                                        expected_policy=expected_policy()).to_dict()
        return result, certificate

    def test_external_policy_and_oracle_are_required_for_task_acceptance(self):
        result, cert = self.generate(task_oracle=None)
        self.assertEqual(result.status, "PRESERVATION_VERIFIED")
        self.assertFalse(result.task_oracle_passed)
        self.assertEqual(cert["final_certification_status"], "PRESERVATION_PROVED")
        for kwargs in ({"expected_policy": expected_policy()}, {"task_oracle": oracle}, {}):
            verdict = IndependentCertificateVerifier().verify(ORIGINAL, EDITED, PROMPT, cert, **kwargs)
            self.assertFalse(verdict.valid)
            self.assertFalse(verdict.task_success_verified)

    def test_benign_policy_bound_edit_passes_and_corruption_is_rejected(self):
        _, cert = self.generate()
        verifier = IndependentCertificateVerifier()
        good = verifier.verify(ORIGINAL, EDITED, PROMPT, cert, expected_policy=expected_policy(),
                               task_oracle=oracle, prover_backend="force_z3")
        self.assertTrue(good.valid, good.reasons)
        self.assertTrue(good.task_success_verified)
        corrupted = copy.deepcopy(cert)
        corrupted["minimum_cost_evidence"]["selected_units"] = ["stable"]
        bad = verifier.verify(ORIGINAL, EDITED, PROMPT, corrupted, expected_policy=expected_policy(),
                              task_oracle=oracle, prover_backend="force_z3")
        self.assertFalse(bad.valid)
        self.assertFalse(bad.task_success_verified)

    def test_wrong_candidate_retries_without_globally_refuting_a_strategy(self):
        candidates = iter((WRONG, EDITED))
        result = run_cegar_adaptive_edit(ORIGINAL, "python", PROMPT, lambda *args: (next(candidates), 1),
                                        expected_policy=expected_policy(), task_oracle=oracle,
                                        max_total_iterations=2, prover_backend="force_z3")
        self.assertEqual((result.status, result.iterations_used, result.final_region), ("CERTIFIED", 2, {"target"}))
        self.assertTrue(all(not c.is_scope_insufficiency and c.refuted_cut_mode_triple is None and not c.recommended_unlock_units for c in result.cegar_history))
        self.assertEqual(result.minimality_evidence.refuted_cut_modes, ())

    def test_rejected_source_assembly_retries_within_the_same_scope(self):
        calls = []
        def generator(plan, iteration, previous):
            calls.append((tuple(h.unit_ids for h in plan.holes), previous))
            if iteration == 1:
                # A real strict assembler rejection, through the ordinary entry point.
                return assemble_spliced_artifact(plan, ["def renamed(x: int) -> int:\n    return x + 2\n"]), 3
            return EDITED, 3
        result = run_cegar_adaptive_edit(ORIGINAL, "python", PROMPT, generator,
                                        expected_policy=expected_policy(), task_oracle=oracle,
                                        max_total_iterations=2, prover_backend="force_z3")
        self.assertEqual((result.status, result.iterations_used), ("CERTIFIED", 2))
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertFalse(calls[1][1].is_scope_insufficiency)
        self.assertFalse(result.generated_token_count_complete)
        self.assertEqual(result.total_generated_tokens, 3)

    def test_unsupported_decoder_abstains_and_unrelated_defects_propagate(self):
        def unsupported(*args):
            raise UnsupportedDecoding("fixture tokenizer unsupported")
        result = run_cegar_adaptive_edit(ORIGINAL, "python", PROMPT, unsupported,
                                        expected_policy=expected_policy(), task_oracle=oracle)
        self.assertEqual((result.status, result.iterations_used, result.edited_source), ("ABSTAINED", 1, ORIGINAL))
        self.assertIn("UnsupportedDecoding", result.abstention_or_failure_reason)
        self.assertFalse(result.generated_token_count_complete)
        def defect(*args):
            raise KeyError("fixture programming defect")
        with self.assertRaises(KeyError):
            run_cegar_adaptive_edit(ORIGINAL, "python", PROMPT, defect, expected_policy=expected_policy())

    def test_infeasible_abstention_is_strict_json_and_is_not_a_solved_task(self):
        source = "def compute_fee(a: int) -> int:\n    return a // 10\n\ndef audit_invoice(a: int) -> int:\n    return a + compute_fee(a)\n"
        prompt = "Modify compute_fee(a, region_code) so region_code is a required second positional argument (no default value), while keeping audit_invoice completely unchanged."
        def must_not_generate(*args):
            self.fail("Infeasible protected conflict must abstain before generation")
        result = run_cegar_adaptive_edit(source, "python", prompt, must_not_generate)
        self.assertEqual(result.status, "ABSTAINED")
        certificate = build_certificate(source, prompt, "python", result)
        encoded = certificate.to_json()
        decoded = json.loads(encoded)
        json.dumps(decoded, allow_nan=False)
        self.assertIsNone(decoded["minimum_cost_evidence"]["achieved_cost"])
        verdict = IndependentCertificateVerifier().verify(source, source, prompt, decoded)
        self.assertEqual(verdict.recomputed_status, "ABSTAINED")
        self.assertFalse(verdict.valid)
        self.assertFalse(verdict.task_success_verified)
        _, successful = self.generate()
        successful["minimum_cost_evidence"]["achieved_cost"] = float("inf")
        invalid = IndependentCertificateVerifier().verify(ORIGINAL, EDITED, PROMPT, successful,
                                                          expected_policy=expected_policy(), task_oracle=oracle)
        self.assertFalse(invalid.valid)
        self.assertEqual(invalid.recomputed_status, "REJECTED")


if __name__ == "__main__":
    unittest.main()
