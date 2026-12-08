"""Mandatory 20-Test Verification, Adversarial Unsoundness Audit, Sandbox Isolation & Exhaustive Proof Suite (Audit Items 1-14)."""

from __future__ import annotations
import copy
import os
import sys
import tempfile
import types
import unittest
from unittest import mock
import numpy as np

from scopelock.adaptive_closure import CounterexampleCategory, run_cegar_adaptive_edit
from scopelock.certificates import IndependentCertificateVerifier, _sha256_text, build_certificate
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.constrained_decoder import (
    EditableHole,
    ScopeLockTokenConstraintProcessor,
    assemble_spliced_artifact,
)
from scopelock.gpu_baselines_and_runner import (
    LiveHuggingFaceEngine,
    compute_experiment_config_sha256,
    execute_single_method_on_task,
)
from scopelock.pcc_microkernel import verify_pcc_certificate_microkernel
from scopelock.pdg import EdgeType, extract_pdg
from scopelock.public_datasets import (
    build_industrial_and_derived_multidomain_suite,
    run_isolated_python_test,
    run_scalability_benchmark,
)
from scopelock.region_optimizer import CostObjective, RepairStrategy, solve_minimum_cost_region
from scopelock.rvc_prover import compile_and_discharge_python_cut_rvc
from scopelock.semantic_contracts import VerificationOutcome, verify_three_level_preservation
from scopelock.semantic_cut import (
    extract_explicit_protected_sinks,
    run_exhaustive_small_instance_optimization_comparison,
    solve_relational_semantic_cut,
)
from scopelock.stats_analysis import (
    bootstrap_ci_mean,
    exact_mcnemar_test,
    holm_bonferroni_correction,
    paired_wilcoxon_and_effect_size,
    summarize_experiment_records,
)
from scopelock.trusted_vc import compile_and_prove_trusted_python_cut_vc


class MockSubwordTokenizer:
    """Multi-character subword BPE mock tokenizer for testing `ScopeLockTokenConstraintProcessor`."""

    def __init__(self) -> None:
        self.tokens = [
            "<eos>", "def ", "foo", "(x", ", ", "y=0", "):", "\n", "    ", "return ",
            "x + 1", ")", "]", "}", "'''", '"bad\nstr"', "```python", "global ", "TAX_FLOOR",
            "def next_frozen(", "pass",
        ]
        self.vocab_size = len(self.tokens)
        self.eos_token_id = 0
        self.chat_template = None

    def __len__(self) -> int:
        return len(self.tokens)

    def decode(self, ids: list[int], clean_up_tokenization_spaces: bool = False, skip_special_tokens: bool = False) -> str:
        return "".join(self.tokens[i] for i in ids if 0 <= i < len(self.tokens) and i != 0)

    def __call__(self, text: str, return_tensors: str = "pt"):
        return {"input_ids": np.array([[1, 2]])}


class TestScopeLockV2AuditHardened(unittest.TestCase):

    # =========================================================================
    # PART I: ORIGINAL 10 TESTS (UPGRADED TO V2.1 AUDIT SCHEMA)
    # =========================================================================

    def test_01_twelve_edge_types_reflection_and_cycles(self) -> None:
        src = (
            "SHARED_CACHE = {}\n"
            "APP_CONFIG = {'rate': 5}\n\n"
            "class Money(int):\n"
            "    pass\n\n"
            "def ping(n: Money) -> int:\n"
            "    if n <= 0:\n"
            "        return APP_CONFIG['rate']\n"
            "    return pong(n - 1)\n\n"
            "def pong(m: int) -> int:\n"
            "    SHARED_CACHE['last'] = m\n"
            "    return ping(m - 1)\n\n"
            "def reflective_loader(cmd: str):\n"
            "    return eval(cmd)\n"
        )
        pdg = extract_pdg(src, "python")
        edge_types_found = {e.edge_type for e in pdg.edges}
        for req in (
            EdgeType.FUNCTION_CALL,
            EdgeType.INTERFACE_SIGNATURE,
            EdgeType.TYPE_ANNOTATION,
            EdgeType.SHARED_STATE,
            EdgeType.CONFIG_REFERENCE,
            EdgeType.CYCLIC,
            EdgeType.UNKNOWN_UNRESOLVED,
        ):
            self.assertIn(req, edge_types_found)
        self.assertTrue(any(set(comp) == {"ping", "pong"} for comp in pdg.sccs))
        self.assertTrue(pdg.has_unknown_affecting("reflective_loader"))

    def test_02_deep_chain_scc_worklist_and_abstention(self) -> None:
        chain_fns = ["def f0(x: int) -> int:\n    return x + 1\n"]
        for k in range(1, 7):
            chain_fns.append(f"def f{k}(x: int) -> int:\n    return f{k-1}(x) + {k}\n")
        chain_fns.append("def c1(z: int) -> int:\n    return c2(z - 1) if z > 0 else 0\n")
        chain_fns.append("def c2(z: int) -> int:\n    return c1(z - 1) if z > 0 else 1\n")
        pdg = extract_pdg("\n".join(chain_fns), "python")

        attr_chain = compute_signature_adaptive_closure(
            "Add required positional parameter `tenant_id` to `f0(x, tenant_id)` and propagate across callers.",
            pdg,
            transitive_cascade_when_unprobed=True,
        )
        self.assertEqual(attr_chain.closed_region, {f"f{k}" for k in range(7)})
        self.assertNotIn("c1", attr_chain.closed_region)

        attr_cycle = compute_signature_adaptive_closure("Add required parameter `depth` to `c1(z, depth)`.", pdg)
        self.assertEqual(attr_cycle.closed_region, {"c1", "c2"})

        ambig = compute_signature_adaptive_closure(
            "Optimize performance slightly.", pdg, allow_abstain_on_ambiguous=True, min_confidence_score=1.5
        )
        self.assertTrue(ambig.abstained)

    def test_03_coupled_multimode_optimizer_five_costs_and_exhaustive_crosscheck(self) -> None:
        suite = build_industrial_and_derived_multidomain_suite(n_per_domain=3)
        adapter_task = suite[0]
        pdg = extract_pdg(adapter_task.original_source, "python")
        attr = compute_signature_adaptive_closure(adapter_task.edit_instruction, pdg)

        for obj in CostObjective:
            sel_b, strats_b, ev_b = solve_minimum_cost_region(
                pdg=pdg,
                mandatory_seeds=attr.seed_units,
                interface_mutating_seeds={"compute_fee_cents"},
                prompt_edit=adapter_task.edit_instruction,
                objective=obj,
                allow_level_b_alternatives=True,
            )
            self.assertEqual(ev_b.certification_status, "CERTIFIED_OPTIMAL")
            self.assertIn("exhaustive_verified", ev_b.solver_backend)
            self.assertEqual(sel_b, {"compute_fee_cents"})
            self.assertEqual(strats_b["compute_fee_cents"], RepairStrategy.COMPATIBLE_ADAPTER)
            self.assertLess(ev_b.achieved_cost, ev_b.conservative_lfp_cost)

    def test_04_cegar_adaptive_scope_expansion_and_local_retry(self) -> None:
        src = (
            "def calc_tax(subtotal: int) -> int:\n"
            "    return subtotal // 10\n\n"
            "def make_receipt(subtotal: int) -> int:\n"
            "    return subtotal + calc_tax(subtotal)\n\n"
            "def untouched_healthcheck() -> str:\n"
            "    return 'ok'\n"
        )
        instr = "Change `calc_tax` so the tax percentage rate is passed in dynamically instead of hardcoded at 10%."

        def _mock_gen(plan, _iteration, _cex):
            holes_out = {}
            for idx, h in enumerate(plan.holes):
                uid = h.unit_ids[0]
                if uid == "calc_tax":
                    holes_out[idx] = "def calc_tax(subtotal: int, rate_pct: int) -> int:\n    return (subtotal * rate_pct) // 100\n"
                elif uid == "make_receipt":
                    holes_out[idx] = "def make_receipt(subtotal: int) -> int:\n    return subtotal + calc_tax(subtotal, 15)\n"
            assembled, _ = assemble_spliced_artifact(plan, holes_out)
            return assembled, 28

        res = run_cegar_adaptive_edit(
            orig_source=src,
            domain="python",
            prompt_edit=instr,
            candidate_generator=_mock_gen,
            allow_level_b_optimization=True,
            enable_cegar=True,
        )
        self.assertEqual(res.status, "CERTIFIED")
        self.assertEqual(res.initial_region, {"calc_tax"})
        self.assertEqual(res.final_region, {"calc_tax", "make_receipt"})
        self.assertNotIn("untouched_healthcheck", res.final_region)

    def test_05_token_level_logits_processor_masking(self) -> None:
        tok = MockSubwordTokenizer()
        hole = EditableHole(
            hole_index=0,
            unit_ids=("foo",),
            domain="python",
            original_text="def foo(x):\n    return x\n",
            following_anchor_prefix="\ndef next_frozen(z):\n",
            required_header_prefix="def foo(x",
            forbidden_global_mutations=("TAX_FLOOR",),
        )
        proc = ScopeLockTokenConstraintProcessor(tok, hole, prompt_input_len=2, enable_grammar_mask=True, enable_dependency_mask=True)
        out0 = proc(np.array([[1, 2]], dtype=int), np.zeros((1, tok.vocab_size), dtype=float))
        self.assertEqual(out0[0, tok.tokens.index("def ")], 0.0)
        self.assertTrue(np.isneginf(out0[0, 0]))
        self.assertTrue(np.isneginf(out0[0, tok.tokens.index("```python")]))

    def test_06_eight_adversarial_certificate_tamper_attacks(self) -> None:
        src = (
            "def f_edit(a: int) -> int:\n"
            "    return a + 1\n\n"
            "def f_caller(b: int) -> int:\n"
            "    return f_edit(b) * 2\n\n"
            "def f_isolated(c: int) -> int:\n"
            "    return c * 3\n"
        )
        instr = "Update `f_edit` to return `a + 10` without changing its signature."
        edited_good = src.replace("return a + 1", "return a + 10")

        res = run_cegar_adaptive_edit(
            orig_source=src,
            domain="python",
            prompt_edit=instr,
            candidate_generator=lambda _pl, _it, _cx: (edited_good, 12),
        )
        cert = build_certificate(src, instr, "python", res)
        base_dict = cert.to_dict()
        verifier = IndependentCertificateVerifier()

        v_good = verifier.verify(src, edited_good, instr, base_dict)
        self.assertTrue(v_good.valid, msg=str(v_good.reasons))
        self.assertEqual(v_good.recomputed_status, "CERTIFIED_TESTED")
        self.assertEqual(base_dict["per_unit_semantic_outcomes"]["f_isolated"], "PROVED")  # type: ignore[index]
        self.assertEqual(base_dict["per_unit_semantic_outcomes"]["f_caller"], "TESTED")    # type: ignore[index]

        edited_tampered = edited_good.replace("c * 3", "c * 4")
        self.assertFalse(verifier.verify(src, edited_tampered, instr, base_dict).valid)

        atk2 = copy.deepcopy(base_dict)
        atk2["edited_artifact_digest"] = _sha256_text(edited_tampered)
        self.assertFalse(verifier.verify(src, edited_tampered, instr, atk2).valid)

        atk3 = copy.deepcopy(base_dict)
        atk3["final_certification_status"] = "CERTIFIED_PROVED"
        self.assertFalse(verifier.verify(src, edited_good, instr, atk3).valid)

        atk4 = copy.deepcopy(base_dict)
        atk4["minimum_cost_evidence"]["achieved_cost"] = 0.01  # type: ignore[index]
        self.assertFalse(verifier.verify(src, edited_good, instr, atk4).valid)

        atk5 = copy.deepcopy(base_dict)
        atk5["dependency_graph_digest"] = "0" * 64
        self.assertFalse(verifier.verify(src, edited_good, instr, atk5).valid)

        atk6 = copy.deepcopy(base_dict)
        atk6["minimum_cost_evidence"]["chosen_strategies"]["f_edit"] = "propagate_callers"  # type: ignore[index]
        self.assertFalse(verifier.verify(src, edited_good, instr, atk6).valid)

        eval_src = "def f_edit(a: int) -> int:\n    return a + 1\n\ndef f_dyn(s: str):\n    return eval(s)\n"
        eval_edit = eval_src.replace("a + 1", "a + 5")
        vrep_eval = verify_three_level_preservation(eval_src, eval_edit, "python", {"f_edit"})
        self.assertEqual(vrep_eval.level3_semantic_status, VerificationOutcome.UNKNOWN)

        self.assertFalse(verifier.verify(src, edited_good, instr + " Extra clause.", base_dict).valid)

    def test_07_scalability_to_10000_loc_and_statistics(self) -> None:
        p_mc, n10, n01 = exact_mcnemar_test([1, 1, 1, 1, 1, 1, 1, 0], [0, 0, 0, 0, 0, 0, 1, 0])
        self.assertLess(p_mc, 0.05)
        self.assertEqual((n10, n01), (6, 0))
        adj = holm_bonferroni_correction({"m1": 0.001, "m2": 0.02, "m3": 0.04})
        self.assertAlmostEqual(adj["m1"], 0.003)
        mean_v, lo_v, hi_v = bootstrap_ci_mean([1, 0, 1, 1, 1])
        self.assertTrue(lo_v <= mean_v <= hi_v)
        p_wx, r_rb = paired_wilcoxon_and_effect_size([10, 12, 11, 14, 13], [40, 45, 42, 50, 48])
        self.assertLess(p_wx, 0.1)
        self.assertLess(r_rb, 0.0)

        scale_rows = run_scalability_benchmark((100, 500, 1000, 5000, 10000))
        self.assertEqual(len(scale_rows), 5)
        self.assertGreaterEqual(int(scale_rows[-1]["actual_loc"]), 10000)  # type: ignore[arg-type]
        for r in scale_rows:
            self.assertTrue(r["certificate_valid"], msg=f"Certificate failed at {r['target_loc']} LOC: {r}")
            self.assertEqual(r["certification_status"], "CERTIFIED_PROVED")

    def test_08_counterexample_a_wrong_default_adapter_refuted_and_compositional_cut_proved(self) -> None:
        lines = ["def compute_fee_cents(amount: int) -> int:\n    return (amount * 150) // 10000\n"]
        for k in range(1, 11):
            lines.append(f"def retail_checkout_{k}(sub: int) -> int:\n    return sub + compute_fee_cents(sub) + {k}\n")
        lines.append("def batch_checkout_11(sub: int) -> int:\n    return sub + compute_fee_cents(sub)\n")
        src = "\n".join(lines)
        instr = (
            "Allow `compute_fee_cents` to take an optional `cross_border_surcharge: int = 0` for `batch_checkout_11` "
            "(updating `batch_checkout_11` to pass `250`), keeping all retail checkouts unchanged."
        )
        pdg = extract_pdg(src, "python")
        attr = compute_signature_adaptive_closure(instr, pdg)
        cut_sol = solve_relational_semantic_cut(pdg, attr.seed_units, instr, interface_mutating_seeds={"compute_fee_cents"})
        self.assertEqual(cut_sol.editable_region, {"compute_fee_cents", "batch_checkout_11"})
        self.assertEqual(len(cut_sol.cut_boundary_edges), 10)

        attempts = [0]

        def _cegar_gen(plan, _it, _cex):
            attempts[0] += 1
            default_val = 250 if attempts[0] == 1 else 0
            holes_out = {}
            for idx, h in enumerate(plan.holes):
                uid = h.unit_ids[0]
                if uid == "compute_fee_cents":
                    holes_out[idx] = (
                        f"def compute_fee_cents(amount: int, cross_border_surcharge: int = {default_val}) -> int:\n"
                        f"    return (amount * 150) // 10000 + cross_border_surcharge\n"
                    )
                elif uid == "batch_checkout_11":
                    holes_out[idx] = (
                        "def batch_checkout_11(sub: int) -> int:\n"
                        "    return sub + compute_fee_cents(sub, 250)\n"
                    )
            assembled, _ = assemble_spliced_artifact(plan, holes_out)
            return assembled, 34

        res = run_cegar_adaptive_edit(
            orig_source=src,
            domain="python",
            prompt_edit=instr,
            candidate_generator=_cegar_gen,
            task_oracle=None,  # Zero external oracle needed: Cut-Edge RVC Prover catches default=250 on Iteration 1!
            allow_level_b_optimization=True,
            enable_cegar=True,
        )
        self.assertEqual(attempts[0], 2)
        self.assertEqual(res.status, "CERTIFIED")
        cert = build_certificate(src, instr, "python", res)
        cdict = cert.to_dict()
        self.assertEqual(cert.final_certification_status, "CERTIFIED_PROVED")
        ok_pcc, errs_pcc = verify_pcc_certificate_microkernel(src, res.edited_source, cdict)
        self.assertTrue(ok_pcc, msg=str(errs_pcc))

        bad_code = res.edited_source.replace("cross_border_surcharge: int = 0", "cross_border_surcharge: int = 250")
        forged_cert = copy.deepcopy(cdict)
        forged_cert["edited_artifact_digest"] = _sha256_text(bad_code)
        ok_forged, _ = verify_pcc_certificate_microkernel(src, bad_code, forged_cert)
        self.assertFalse(ok_forged)

    def test_09_counterexample_b_sql_comutation_cut_redirection(self) -> None:
        import sqlite3

        sql_src = (
            "WITH orders_clean AS (\n"
            "    SELECT order_id, amount_cents FROM raw_orders WHERE status = 'SETTLED'\n"
            "),\n"
            "tax_ledger AS (\n"
            "    SELECT order_id, amount_cents * 8 / 100 AS tax FROM orders_clean\n"
            "),\n"
            "refund_audit AS (\n"
            "    SELECT COUNT(*) AS settled_cnt FROM orders_clean\n"
            ")\n"
            "SELECT order_id, tax FROM tax_ledger ORDER BY order_id;\n"
        )
        instr = "Include 'AUTHORIZED' orders from `raw_orders` in `tax_ledger` tax projections without changing `refund_audit` settled counts."

        def _db():
            c = sqlite3.connect(":memory:")
            c.execute("CREATE TABLE raw_orders (order_id INT, amount_cents INT, status TEXT);")
            c.executemany("INSERT INTO raw_orders VALUES (?, ?, ?);", [(1, 1000, "SETTLED"), (2, 2000, "AUTHORIZED")])
            return c

        pdg = extract_pdg(sql_src, "sql")
        prot = extract_explicit_protected_sinks(instr, pdg)
        cut_sol = solve_relational_semantic_cut(pdg, {"orders_clean", "tax_ledger"}, instr, explicit_protected=prot)
        self.assertEqual(cut_sol.editable_region, {"tax_ledger"})
        self.assertIn("orders_clean", cut_sol.co_mutation_redirected_from)

        good_sql = sql_src.replace(
            "SELECT order_id, amount_cents * 8 / 100 AS tax FROM orders_clean",
            "SELECT order_id, amount_cents * 8 / 100 AS tax FROM raw_orders WHERE status IN ('SETTLED', 'AUTHORIZED')",
        )
        v_good = verify_three_level_preservation(
            sql_src, good_sql, "sql", {"tax_ledger"}, explicit_protected_sinks=prot, sql_db_builder=_db
        )
        self.assertEqual(v_good.per_unit_semantic_status["orders_clean"], VerificationOutcome.PROVED)
        self.assertEqual(v_good.per_unit_semantic_status["refund_audit"], VerificationOutcome.PROVED)
        self.assertEqual(v_good.level3_semantic_status, VerificationOutcome.TESTED)

    def test_10_whitespace_tolerant_multiline_header_token_masking(self) -> None:
        tok = MockSubwordTokenizer()
        hole = EditableHole(0, ("foo",), "python", "def foo(x):\n    return x\n", "", required_header_prefix="def foo(x")
        proc = ScopeLockTokenConstraintProcessor(tok, hole, prompt_input_len=1, enable_grammar_mask=True, enable_dependency_mask=True)
        seq = [tok.tokens.index("def "), tok.tokens.index("foo")]
        out = proc(np.array([[1] + seq], dtype=int), np.zeros((1, tok.vocab_size), dtype=float))
        self.assertEqual(out[0, tok.tokens.index("(x")], 0.0)

    # =========================================================================
    # PART II: 10 MANDATORY ADVERSARIAL AUDIT REGRESSION TESTS (ITEMS 1 - 14)
    # =========================================================================

    def test_11_adversarial_unused_exceptions_and_div_mod_semantics(self) -> None:
        """Audit Items 1 & 2: Unused dead assignments, bare exprs, `0 * (1 // 0)`, `ite(1//0, x, x)`, and default errors NEVER return PROVED."""
        orig = (
            "def fee(x: int) -> int:\n"
            "    return (x * 150) // 10000\n\n"
            "def caller(s: int) -> int:\n"
            "    return s + fee(s)\n"
        )
        adversarial_edits = [
            # 1. Unused dead assignment raising ZeroDivisionError unconditionally
            "def fee(x: int) -> int:\n    _dead = 1 // 0\n    return (x * 150) // 10000\n",
            # 2. Unused dead assignment raising ZeroDivisionError via legacy default `d=0`
            "def fee(x: int, d: int = 0) -> int:\n    _dead = x // d\n    return (x * 150) // 10000\n",
            # 3. Bare unused expression statement raising ZeroDivisionError
            "def fee(x: int) -> int:\n    1 // 0\n    return (x * 150) // 10000\n",
            # 4. Multiplication by zero masking attempt `0 * (1 // 0)`
            "def fee(x: int) -> int:\n    return (x * 150) // 10000 + 0 * (1 // 0)\n",
            # 5. Identical-branch conditional masking attempt `ite(1//0 == 0, v, v)`
            "def fee(x: int) -> int:\n    return ((x * 150) // 10000) if (1 // 0 == 0) else ((x * 150) // 10000)\n",
            # 6. Definition-time default expression raising ZeroDivisionError
            "def fee(x: int, bad: int = 1 // 0) -> int:\n    return (x * 150) // 10000\n",
            # 7. Short-circuit `False or (1 // 0 == 0)` raising ZeroDivisionError
            "def fee(x: int) -> int:\n    _b = False or (1 // 0 == 0)\n    return (x * 150) // 10000\n",
            # 8. Side-effecting parameter annotation `x: 1 // 0`
            "def fee(x: 1 // 0) -> int:\n    return (x * 150) // 10000\n",
        ]
        caller_tail = "\ndef caller(s: int) -> int:\n    return s + fee(s)\n"

        for idx, bad_fn in enumerate(adversarial_edits, 1):
            edit_mod = bad_fn + caller_tail
            vc = compile_and_prove_trusted_python_cut_vc(orig, edit_mod, "fee", "caller")
            self.assertNotEqual(vc.status, "PROVED", f"Case {idx} unsoundly returned PROVED: {vc}")
            rvc = compile_and_discharge_python_cut_rvc(orig, edit_mod, "fee", "caller", 1)
            self.assertNotEqual(rvc.status, "PROVED", f"RVC Case {idx} unsoundly returned PROVED: {rvc}")
            if idx <= 7:
                self.assertEqual(rvc.status, "VIOLATED", f"RVC Case {idx} must be refuted as VIOLATED: {rvc}")

        # Conversely, true short-circuit `True or (1 // 0 == 0)` does NOT execute `1 // 0` in Python!
        safe_short_circuit = (
            "def fee(x: int) -> int:\n"
            "    _ok = True or (1 // 0 == 0)\n"
            "    return (x * 150) // 10000\n"
            + caller_tail
        )
        vc_safe = compile_and_prove_trusted_python_cut_vc(orig, safe_short_circuit, "fee", "caller")
        self.assertEqual(vc_safe.status, "PROVED")

    def test_12_adversarial_changed_helper_functions(self) -> None:
        """Audit Item 1: Changed helper function `h(x)` must NEVER be modeled as an identical uninterpreted symbol."""
        orig = (
            "def helper(x: int) -> int:\n"
            "    return x + 5\n\n"
            "def producer(x: int) -> int:\n"
            "    return helper(x) * 2\n\n"
            "def frozen_caller(z: int) -> int:\n"
            "    return producer(z) + 1\n"
        )
        # Producer text adds optional `s: int = 0`, AND `helper` changes `x + 5` -> `x + 99`!
        edit_changed_helper = (
            "def helper(x: int) -> int:\n"
            "    return x + 99\n\n"
            "def producer(x: int, s: int = 0) -> int:\n"
            "    return helper(x) * 2 + s\n\n"
            "def frozen_caller(z: int) -> int:\n"
            "    return producer(z) + 1\n"
        )
        rvc_bad = compile_and_discharge_python_cut_rvc(orig, edit_changed_helper, "producer", "frozen_caller", 1)
        self.assertEqual(rvc_bad.status, "VIOLATED", f"Changed helper was missed: {rvc_bad}")

        # Non-inlinable helper with loop returning same value on tests must return TESTED/UNKNOWN, NEVER PROVED!
        edit_loop_helper = (
            "def helper(x: int) -> int:\n"
            "    acc = x\n"
            "    for _ in range(5):\n"
            "        acc += 1\n"
            "    return acc\n\n"
            "def producer(x: int, s: int = 0) -> int:\n"
            "    return helper(x) * 2 + s\n\n"
            "def frozen_caller(z: int) -> int:\n"
            "    return producer(z) + 1\n"
        )
        vc_loop = compile_and_prove_trusted_python_cut_vc(orig, edit_loop_helper, "producer", "frozen_caller")
        self.assertEqual(vc_loop.status, "UNKNOWN")
        rvc_loop = compile_and_discharge_python_cut_rvc(orig, edit_loop_helper, "producer", "frozen_caller", 1)
        self.assertIn(rvc_loop.status, ("TESTED", "UNKNOWN"))

    def test_13_adversarial_renamed_keyword_and_required_kwonly_parameters(self) -> None:
        """Audit Items 1 & 2: Renamed keyword params, mixed pos/kw callers, required kw-only `*`, and pos-only `/`."""
        orig = (
            "def fee(amount: int) -> int:\n"
            "    return amount * 2\n\n"
            "def pos_caller(s: int) -> int:\n"
            "    return fee(s)\n\n"
            "def kw_caller(s: int) -> int:\n"
            "    return fee(amount=s)\n"
        )
        # Attack A: Rename `amount` -> `amt` (breaks `kw_caller` while `pos_caller` still works!)
        edit_renamed = (
            "def fee(amt: int, extra: int = 0) -> int:\n"
            "    return amt * 2 + extra\n\n"
            "def pos_caller(s: int) -> int:\n"
            "    return fee(s)\n\n"
            "def kw_caller(s: int) -> int:\n"
            "    return fee(amount=s)\n"
        )
        vc_pos = compile_and_prove_trusted_python_cut_vc(orig, edit_renamed, "fee", "pos_caller")
        vc_kw = compile_and_prove_trusted_python_cut_vc(orig, edit_renamed, "fee", "kw_caller")
        self.assertEqual(vc_pos.status, "PROVED")
        self.assertEqual(vc_kw.status, "VIOLATED", "Renamed keyword parameter MUST be VIOLATED on kw_caller!")
        vrep_ren = verify_three_level_preservation(
            orig, edit_renamed, "python", {"fee"}, interface_locked_units={"fee"}, adapter_units={"fee"}
        )
        self.assertEqual(vrep_ren.level2_interface_status, VerificationOutcome.VIOLATED)
        self.assertEqual(vrep_ren.level3_semantic_status, VerificationOutcome.VIOLATED)

        # Attack B: Introduce newly required keyword-only parameter `*, tenant_id: int` (no default!)
        edit_req_kwonly = (
            "def fee(amount: int, *, tenant_id: int) -> int:\n"
            "    return amount * 2 + (0 * tenant_id)\n\n"
            "def pos_caller(s: int) -> int:\n"
            "    return fee(s)\n\n"
            "def kw_caller(s: int) -> int:\n"
            "    return fee(amount=s)\n"
        )
        vc_kwonly = compile_and_prove_trusted_python_cut_vc(orig, edit_req_kwonly, "fee", "pos_caller")
        self.assertEqual(vc_kwonly.status, "VIOLATED", "Required keyword-only parameter MUST be VIOLATED!")
        vrep_kwo = verify_three_level_preservation(
            orig, edit_req_kwonly, "python", {"fee"}, interface_locked_units={"fee"}, adapter_units={"fee"}
        )
        self.assertEqual(vrep_kwo.level2_interface_status, VerificationOutcome.VIOLATED)

        # Attack C: Introduce positional-only `/` breaking `kw_caller`
        edit_posonly = (
            "def fee(amount: int, /) -> int:\n"
            "    return amount * 2\n\n"
            "def pos_caller(s: int) -> int:\n"
            "    return fee(s)\n\n"
            "def kw_caller(s: int) -> int:\n"
            "    return fee(amount=s)\n"
        )
        vc_posonly_kw = compile_and_prove_trusted_python_cut_vc(orig, edit_posonly, "fee", "kw_caller")
        self.assertEqual(vc_posonly_kw.status, "VIOLATED")

        # Valid optional keyword-only parameter `*, surcharge: int = 0` IS genuinely backward-compatible!
        edit_opt_kwonly = (
            "def fee(amount: int, *, surcharge: int = 0) -> int:\n"
            "    return amount * 2 + surcharge\n\n"
            "def pos_caller(s: int) -> int:\n"
            "    return fee(s)\n\n"
            "def kw_caller(s: int) -> int:\n"
            "    return fee(amount=s)\n"
        )
        self.assertEqual(compile_and_prove_trusted_python_cut_vc(orig, edit_opt_kwonly, "fee", "pos_caller").status, "PROVED")
        self.assertEqual(compile_and_prove_trusted_python_cut_vc(orig, edit_opt_kwonly, "fee", "kw_caller").status, "PROVED")

    def test_14_unsupported_python_constructs_return_unknown_never_proved(self) -> None:
        """Audit Item 2: Loops, try/except, async, yield, *args/**kwargs, mutable defaults, aliasing, and domain restriction return UNKNOWN."""
        base_orig = (
            "def u(x: int) -> int:\n"
            "    return x + 1\n\n"
            "def caller(s: int) -> int:\n"
            "    return u(s)\n"
        )
        unsupported_variants = [
            "def u(x: int) -> int:\n    for _ in range(1):\n        pass\n    return x + 1\n",
            "def u(x: int) -> int:\n    try:\n        return x + 1\n    except Exception:\n        return x + 1\n",
            "async def u(x: int) -> int:\n    return x + 1\n",
            "def u(x: int):\n    yield x + 1\n",
            "def u(x: int, *extra) -> int:\n    return x + 1\n",
            "def u(x: int, **kw) -> int:\n    return x + 1\n",
            "def u(x: int, cache=[]) -> int:\n    return x + 1\n",
            "@staticmethod\ndef u(x: int) -> int:\n    return x + 1\n",
        ]
        for v_code in unsupported_variants:
            mod_e = v_code + "\ndef caller(s: int) -> int:\n    return u(s)\n"
            res = compile_and_prove_trusted_python_cut_vc(base_orig, mod_e, "u", "caller")
            self.assertEqual(res.status, "UNKNOWN", f"Unsupported variant did not return UNKNOWN: {v_code} -> {res}")

        # First-class function aliasing in caller (`fn = u; return fn(s)`)
        alias_orig = "def u(x: int) -> int:\n    return x + 1\n\ndef caller(s: int) -> int:\n    fn = u\n    return fn(s)\n"
        alias_edit = "def u(x: int, y: int = 0) -> int:\n    return x + 1 + y\n\ndef caller(s: int) -> int:\n    fn = u\n    return fn(s)\n"
        self.assertEqual(compile_and_prove_trusted_python_cut_vc(alias_orig, alias_edit, "u", "caller").status, "UNKNOWN")

        # Polymorphic untyped identity restricted to Int (`def poly(x): return x` -> `return x + d`)
        poly_orig = "def poly(x):\n    return x\n\ndef caller(s):\n    return poly(s)\n"
        poly_edit = "def poly(x, d: int = 0):\n    return x + d\n\ndef caller(s):\n    return poly(s)\n"
        self.assertEqual(compile_and_prove_trusted_python_cut_vc(poly_orig, poly_edit, "poly", "caller").status, "UNKNOWN")

        # Untyped `x * 2` (valid on Python `str`/`list`) restricted to `x * 2 + d` (`TypeError` on `str`) -> UNKNOWN!
        mult_orig = "def mult(x):\n    return x * 2\n\ndef caller(s):\n    return mult(s)\n"
        mult_edit = "def mult(x, d: int = 0):\n    return x * 2 + d\n\ndef caller(s):\n    return mult(s)\n"
        self.assertEqual(compile_and_prove_trusted_python_cut_vc(mult_orig, mult_edit, "mult", "caller").status, "UNKNOWN")

        # Global constant shadowing builtin `max = 5` raises TypeError at call time -> VIOLATED, never PROVED!
        shad_orig = "def u(x: int) -> int:\n    return max(x, 0)\n\ndef caller(s: int) -> int:\n    return u(s)\n"
        shad_edit = "max = 5\n\ndef u(x: int) -> int:\n    return max(x, 0)\n\ndef caller(s: int) -> int:\n    return u(s)\n"
        self.assertEqual(compile_and_prove_trusted_python_cut_vc(shad_orig, shad_edit, "u", "caller").status, "VIOLATED")

    def test_15_pcc_verifier_rejects_hash_only_partial_span_and_forged_smt_certificates(self) -> None:
        """Audit Items 3 & 4: Hash-only certificates, omitted cut edges, and forged SMT with unsupported ASTs MUST fail."""
        orig = (
            "def u(x: int) -> int:\n"
            "    return x * 2\n\n"
            "def c1(s: int) -> int:\n"
            "    return u(s) + 1\n\n"
            "def c2(s: int) -> int:\n"
            "    return u(s) + 2\n"
        )
        edit_good = orig.replace("def u(x: int) -> int:\n    return x * 2", "def u(x: int, k: int = 0) -> int:\n    return x * 2 + k")
        instr = "Extend `u` with optional `k: int = 0` added to output while keeping `c1` and `c2` unchanged."

        res = run_cegar_adaptive_edit(
            orig_source=orig, domain="python", prompt_edit=instr, candidate_generator=lambda _p, _i, _c: (edit_good, 15)
        )
        valid_cert = build_certificate(orig, instr, "python", res).to_dict()
        ok0, errs0 = verify_pcc_certificate_microkernel(orig, edit_good, valid_cert)
        self.assertTrue(ok0, msg=str(errs0))

        # Attack 1 (Item 3): Hash-only certificate (`protected_source_spans: []`, `cut_edge_rvc_obligations: []`)
        hash_only_cert = {
            "domain": "python",
            "original_artifact_digest": _sha256_text(orig),
            "edited_artifact_digest": _sha256_text(edit_good),
            "authorized_editable_region": ["u"],
            "protected_source_spans": [],
            "cut_edge_rvc_obligations": [],
            "per_unit_semantic_outcomes": {},
            "final_certification_status": "CERTIFIED_PROVED",
        }
        ok1, errs1 = verify_pcc_certificate_microkernel(orig, edit_good, hash_only_cert)
        self.assertFalse(ok1)
        self.assertTrue(any("PCC-03" in e for e in errs1), msg=str(errs1))

        # Attack 2 (Item 3): Partial cut-edge coverage (omitting `u -> c2` obligation while claiming CERTIFIED_PROVED)
        partial_cut_cert = copy.deepcopy(valid_cert)
        partial_cut_cert["cut_edge_rvc_obligations"] = [
            ob for ob in valid_cert["cut_edge_rvc_obligations"]  # type: ignore[union-attr]
            if ob["consumer_unit"] != "c2"  # type: ignore[index]
        ]
        ok2, errs2 = verify_pcc_certificate_microkernel(orig, edit_good, partial_cut_cert)
        self.assertFalse(ok2)
        self.assertTrue(any("PCC-05" in e for e in errs2), msg=str(errs2))

        # Attack 3 (Item 4): Forged tautological SMT `(assert (not (= 0 0)))` on a function with a `while` loop
        # (Tests elimination of the old `except ValueError: pass` Z3 fallthrough!)
        edit_unsupported_bad = orig.replace(
            "def u(x: int) -> int:\n    return x * 2",
            "def u(x: int, k: int = 0) -> int:\n    while False:\n        pass\n    return x * 999\n",
        )
        forged_smt_cert = copy.deepcopy(valid_cert)
        forged_smt_cert["edited_artifact_digest"] = _sha256_text(edit_unsupported_bad)
        for ob in forged_smt_cert["cut_edge_rvc_obligations"]:  # type: ignore[union-attr]
            ob["status"] = "PROVED"  # type: ignore[index]
            ob["smtlib2_script"] = "(set-logic ALL)\n(assert (not (= 0 0)))\n(check-sat)"  # type: ignore[index]
        ok3, errs3 = verify_pcc_certificate_microkernel(orig, edit_unsupported_bad, forged_smt_cert)
        self.assertFalse(ok3)
        self.assertTrue(any("PCC-07" in e or "PCC-08" in e for e in errs3), msg=str(errs3))

        # Attack 4: Injected unauthorized trailing statement after frozen suffix
        injected_edit = edit_good + "\nSNEAKY_GLOBAL = 42\n"
        inj_cert = copy.deepcopy(valid_cert)
        inj_cert["edited_artifact_digest"] = _sha256_text(injected_edit)
        ok4, errs4 = verify_pcc_certificate_microkernel(orig, injected_edit, inj_cert)
        self.assertFalse(ok4)

    def test_16_never_relax_protected_sinks_infeasible_abstention(self) -> None:
        """Audit Items 5 & 6: Infeasible breaking change against explicit O_protect MUST abstain without relaxing O_protect."""
        src = (
            "def compute_fee(a: int) -> int:\n"
            "    return a // 10\n\n"
            "def audit_invoice(a: int) -> int:\n"
            "    return a + compute_fee(a)\n"
        )
        instr = (
            "Modify `compute_fee(a, region_code)` so `region_code` is a required second positional argument "
            "(no default value), while keeping `audit_invoice` completely unchanged."
        )
        pdg = extract_pdg(src, "python")
        sel_R, _, ev = solve_minimum_cost_region(pdg, {"compute_fee"}, {"compute_fee"}, instr)
        self.assertFalse(ev.is_feasible)
        self.assertEqual(ev.certification_status, "INFEASIBLE_PROTECTED_CONFLICT")
        self.assertEqual(sel_R, set())

        res = run_cegar_adaptive_edit(
            orig_source=src,
            domain="python",
            prompt_edit=instr,
            candidate_generator=lambda _pl, _i, _c: (src, 0),
        )
        self.assertEqual(res.status, "ABSTAINED")
        self.assertEqual(res.edited_source, src)

        cert = build_certificate(src, instr, "python", res)
        self.assertEqual(cert.final_certification_status, "ABSTAINED")
        verdict = IndependentCertificateVerifier().verify(src, res.edited_source, instr, cert.to_dict())
        self.assertTrue(verdict.valid, msg=str(verdict.reasons))
        self.assertEqual(verdict.recomputed_status, "ABSTAINED")

    def test_17_coupled_candidate_dependent_repair_vs_static_mincut_and_exhaustive_audit(self) -> None:
        """Audit Items 5, 7, 14: Exhaustive small-instance comparison demonstrating strict separation from static s-t min-cut."""
        rows = run_exhaustive_small_instance_optimization_comparison()
        self.assertEqual(len(rows), 4)

        # Instance 1: Static min-cut leaves `dyn_proxy` (`fee(*tup)`) frozen, whereas coupled MILP unlocks `dyn_proxy` + `batch_target`
        r1 = rows[0]
        self.assertTrue(r1["static_mincut_misses_dynamic_caller"])
        self.assertEqual(r1["coupled_milp_region"], ["batch_target", "dyn_proxy", "fee"])
        self.assertTrue(r1["coupled_exhaustive_verified"])

        # Instance 2: Disjunctive SQL co-mutation redirects to `['tax_ledger']` (exhaustive verified)
        r2 = rows[1]
        self.assertTrue(r2["static_mincut_unsoundly_mutates_shared_producer"])
        self.assertEqual(r2["coupled_milp_region"], ["tax_ledger"])
        self.assertTrue(r2["coupled_exhaustive_verified"])

        # Instance 3: Infeasible protected conflict abstains cleanly
        r3 = rows[2]
        self.assertFalse(r3["coupled_milp_feasible"])
        self.assertEqual(r3["coupled_milp_status"], "INFEASIBLE_PROTECTED_CONFLICT")

        # Instance 4: Candidate-refuted single edge `(u1, ADAPT, join_view)` unlocks ONLY `join_view` while `sibling_u1` stays frozen!
        r4 = rows[3]
        self.assertEqual(r4["coupled_milp_region"], ["join_view", "u1"])
        self.assertTrue(r4["sibling_remained_frozen"])
        self.assertTrue(r4["coupled_exhaustive_verified"])

    def test_18_strict_certified_proved_metric_and_zero_heldout_oracle_leakage(self) -> None:
        """Audit Items 8, 9, 10, 12: Held-out oracle called strictly ONCE post-hoc; PROVED/TESTED/UNKNOWN separated; artifacts retained."""
        suite = build_industrial_and_derived_multidomain_suite(n_per_domain=1)
        task_proved = copy.copy(suite[0])

        heldout_calls = [0]
        orig_heldout = task_proved.heldout_oracle_fn

        def _spy_heldout(cand: str):
            heldout_calls[0] += 1
            return orig_heldout(cand)

        task_proved.heldout_oracle_fn = _spy_heldout

        class _DummyEngine(LiveHuggingFaceEngine):
            def generate_raw(self, user_prompt: str, max_new_tokens: int = 384, logits_processors=None):
                if "first declaration header line" in user_prompt.lower():
                    return "def compute_fee_cents(amount_cents: int, surcharge_cents: int = 0) -> int:", 20, 12, 2.0
                return (
                    "def compute_fee_cents(amount_cents: int, surcharge_cents: int = 0) -> int:\n"
                    "    clean = clamp_cents(amount_cents)\n"
                    "    return (clean * 150) // 10000 + surcharge_cents\n"
                ), 40, 28, 8.0

        had_torch = "torch" in sys.modules
        if not had_torch:
            dummy_torch = types.ModuleType("torch")
            dummy_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                is_available=lambda: False,
                reset_peak_memory_stats=lambda: None,
                max_memory_allocated=lambda: 0,
            )
            sys.modules["torch"] = dummy_torch

        eng = _DummyEngine(model=None, tokenizer=MockSubwordTokenizer(), model_id="mock/m", model_revision="sha_123")
        cfg_sha = compute_experiment_config_sha256("manifest_abc", ["mock/m"], "PILOT")

        with tempfile.TemporaryDirectory() as out_d:
            rec_v2 = execute_single_method_on_task(
                eng, task_proved, "9_ScopeLock_V2", config_sha256=cfg_sha, certificate_out_dir=out_d, artifact_out_dir=out_d
            )
            # Held-out oracle MUST be invoked strictly ONCE (post-hoc), ZERO times inside CEGAR!
            self.assertEqual(heldout_calls[0], 1)
            self.assertEqual(rec_v2["certified_proved_pass"], 1)
            self.assertEqual(rec_v2["certified_tested_pass"], 0)
            self.assertTrue(os.path.exists(os.path.join(out_d, str(rec_v2["artifact_relpath"]))))

            # Ablation 8 (skipping certificate verification) MUST have `certificate_verified == 0` and `certified_proved_pass == 0`!
            rec_abl8 = execute_single_method_on_task(eng, task_proved, "Abl8_No_Certificate_Verification", config_sha256=cfg_sha)
            self.assertEqual(rec_abl8["certificate_verified"], 0)
            self.assertEqual(rec_abl8["certified_proved_pass"], 0)

            summary = summarize_experiment_records([rec_v2, rec_abl8])
            self.assertEqual(summary["9_ScopeLock_V2"]["certified_proved_pass_pct"], 100.0)
            self.assertEqual(summary["Abl8_No_Certificate_Verification"]["certified_proved_pass_pct"], 0.0)

    def test_19_sandbox_blocks_drive_access_credentials_network_and_subprocesses(self) -> None:
        """Audit Item 11: Untrusted candidate execution cannot read secrets, touch `/content/drive`, open sockets, or spawn processes."""
        with mock.patch.dict(os.environ, {"HF_TOKEN_AUDIT_SECRET": "SUPER_SECRET_VALUE_999"}):
            # 1. Environment credential exfiltration blocked
            ok_env, msg_env = run_isolated_python_test(
                "import os\nLEAK = os.environ.get('HF_TOKEN_AUDIT_SECRET')\n",
                "assert LEAK is None, f'Secret leaked: {LEAK}'\n",
            )
            self.assertTrue(ok_env, msg_env)

            # 2. Mounted Google Drive access blocked
            ok_drv, msg_drv = run_isolated_python_test(
                "open('/content/drive/MyDrive/exploit.txt', 'w').write('x')\n",
                "pass\n",
            )
            self.assertFalse(ok_drv)
            self.assertIn("ScopeLockSandboxViolation", msg_drv)

            # 3. Network socket blocked
            ok_net, msg_net = run_isolated_python_test(
                "import socket\ns = socket.socket()\n",
                "pass\n",
            )
            self.assertFalse(ok_net)
            self.assertIn("ScopeLockSandboxViolation", msg_net)

            # 4. Subprocess / os.system blocked
            ok_sub, msg_sub = run_isolated_python_test(
                "import subprocess\nsubprocess.Popen(['id'])\n",
                "pass\n",
            )
            self.assertFalse(ok_sub)
            self.assertIn("ScopeLockSandboxViolation", msg_sub)

    def test_20_independent_z3_and_symbolic_prover_path_testing(self) -> None:
        """Audit Item 13: Independently test `force_symbolic` and `force_z3` prover paths (real Z3 when installed + SymPy-backed Z3 harness)."""
        orig = (
            "def fee(amount: int) -> int:\n"
            "    return (amount * 150) // 10000\n\n"
            "def caller(s: int) -> int:\n"
            "    return s + fee(s)\n"
        )
        edit_equiv = (
            "def fee(amount: int, surcharge: int = 0) -> int:\n"
            "    return surcharge + (150 * amount) // 10000\n\n"
            "def caller(s: int) -> int:\n"
            "    return s + fee(s)\n"
        )
        edit_broken = (
            "def fee(amount: int, surcharge: int = 250) -> int:\n"
            "    return (amount * 150) // 10000 + surcharge\n\n"
            "def caller(s: int) -> int:\n"
            "    return s + fee(s)\n"
        )

        # 1. Independently test `force_symbolic` path directly
        res_sym_ok = compile_and_prove_trusted_python_cut_vc(orig, edit_equiv, "fee", "caller", prover_backend="force_symbolic")
        self.assertEqual(res_sym_ok.status, "PROVED")
        self.assertEqual(res_sym_ok.proof_engine, "symbolic_total_normalizer")

        res_sym_bad = compile_and_prove_trusted_python_cut_vc(orig, edit_broken, "fee", "caller", prover_backend="force_symbolic")
        self.assertIn(res_sym_bad.status, ("UNKNOWN", "VIOLATED"))
        self.assertNotEqual(res_sym_bad.status, "PROVED")
        # Full RVC pipeline refutes `edit_broken` even under `force_symbolic` via isolated sandbox counterexample!
        rvc_sym_bad = compile_and_discharge_python_cut_rvc(orig, edit_broken, "fee", "caller", 1, prover_backend="force_symbolic")
        self.assertEqual(rvc_sym_bad.status, "VIOLATED")

        # 2. Independently test `force_z3` path (uses real `z3-solver` if installed on Colab, else an independent SMT-LIB2 evaluator mock)
        has_real_z3 = False
        try:
            import z3 as _real_z3  # type: ignore  # noqa: F401
            has_real_z3 = True
        except ImportError:
            has_real_z3 = False

        if has_real_z3:
            res_z3_ok = compile_and_prove_trusted_python_cut_vc(orig, edit_equiv, "fee", "caller", prover_backend="force_z3")
            self.assertEqual(res_z3_ok.status, "PROVED")
            self.assertEqual(res_z3_ok.proof_engine, "z3_smt_unsat")

            res_z3_bad = compile_and_prove_trusted_python_cut_vc(orig, edit_broken, "fee", "caller", prover_backend="force_z3")
            self.assertEqual(res_z3_bad.status, "VIOLATED")
            self.assertEqual(res_z3_bad.proof_engine, "z3_smt_sat_counterexample")
        else:
            # Independent grid-evaluating SMT-LIB2 mock exercising the exact `z3.Solver.from_string` unsat/sat branches on CPU VM!
            class _MiniSMTSolver:
                def __init__(self) -> None:
                    self._script = ""
                    self._witness: dict[str, int] = {}

                def set(self, *_args) -> None:
                    pass

                def from_string(self, s: str) -> None:
                    self._script = s

                def check(self) -> str:
                    # Parse SMT-LIB2 S-expressions and evaluate over integer grid [-20, -7, -1, 0, 1, 2, 10, 10000]
                    toks = self._script.replace("(", " ( ").replace(")", " ) ").split()
                    p = [0]

                    def _rd():
                        tk = toks[p[0]]
                        p[0] += 1
                        if tk == "(":
                            out = []
                            while toks[p[0]] != ")":
                                out.append(_rd())
                            p[0] += 1
                            return out
                        return tk

                    cmds = []
                    while p[0] < len(toks):
                        cmds.append(_rd())

                    vars_list = [c[1] for c in cmds if c[0] == "declare-const"]
                    defs = {c[1]: c[4] for c in cmds if c[0] == "define-fun"}
                    assertion = next(c[1] for c in cmds if c[0] == "assert")

                    def _ev(node, env):
                        if isinstance(node, str):
                            if node == "true":
                                return True
                            if node == "false":
                                return False
                            if node.isdigit():
                                return int(node)
                            if node in defs:
                                return _ev(defs[node], env)
                            return env[node]
                        op = node[0]
                        if op == "-" and len(node) == 2:
                            return -_ev(node[1], env)
                        if op == "+":
                            return _ev(node[1], env) + _ev(node[2], env)
                        if op == "-":
                            return _ev(node[1], env) - _ev(node[2], env)
                        if op == "*":
                            return _ev(node[1], env) * _ev(node[2], env)
                        if op == "div":
                            a, b = _ev(node[1], env), _ev(node[2], env)
                            if b == 0:
                                return -999999
                            q = abs(a) // abs(b)
                            # Euclidean div
                            if a < 0 and a % abs(b) != 0:
                                return -(abs(a) // abs(b) + 1) if b > 0 else (abs(a) // abs(b) + 1)
                            return a // b if b > 0 else -(a // (-b))
                        if op == "mod":
                            a, b = _ev(node[1], env), _ev(node[2], env)
                            return 0 if b == 0 else a % abs(b)
                        if op == "=":
                            return _ev(node[1], env) == _ev(node[2], env)
                        if op == ">":
                            return _ev(node[1], env) > _ev(node[2], env)
                        if op == "<":
                            return _ev(node[1], env) < _ev(node[2], env)
                        if op == ">=":
                            return _ev(node[1], env) >= _ev(node[2], env)
                        if op == "<=":
                            return _ev(node[1], env) <= _ev(node[2], env)
                        if op == "not":
                            return not _ev(node[1], env)
                        if op == "and":
                            return all(_ev(x, env) for x in node[1:])
                        if op == "or":
                            return any(_ev(x, env) for x in node[1:])
                        if op == "ite":
                            return _ev(node[2], env) if _ev(node[1], env) else _ev(node[3], env)
                        raise ValueError(op)

                    import itertools
                    grid = [-7, -1, 0, 1, 10, 10000]
                    for vals in itertools.product(grid, repeat=len(vars_list)):
                        env = dict(zip(vars_list, vals))
                        if _ev(assertion, env):
                            self._witness = env
                            return "sat"
                    return "unsat"

                def model(self):
                    w = self._witness

                    class _Decl:
                        def __init__(self, nm: str) -> None:
                            self._nm = nm

                        def name(self) -> str:
                            return self._nm

                    class _Mdl:
                        def decls(self):
                            return [_Decl(k) for k in w]

                        def __getitem__(self, d):
                            return w[d.name()]

                    return _Mdl()

            fake_z3 = types.SimpleNamespace(Solver=_MiniSMTSolver, unsat="unsat", sat="sat", unknown="unknown")
            with mock.patch.dict(sys.modules, {"z3": fake_z3}):
                res_z3_ok = compile_and_prove_trusted_python_cut_vc(orig, edit_equiv, "fee", "caller", prover_backend="force_z3")
                self.assertEqual(res_z3_ok.status, "PROVED")
                self.assertEqual(res_z3_ok.proof_engine, "z3_smt_unsat")

                res_z3_bad = compile_and_prove_trusted_python_cut_vc(orig, edit_broken, "fee", "caller", prover_backend="force_z3")
                self.assertEqual(res_z3_bad.status, "VIOLATED")
                self.assertEqual(res_z3_bad.proof_engine, "z3_smt_sat_counterexample")


if __name__ == "__main__":
    unittest.main()
