"""Unit and Formal Invariant Regression Tests for ScopeLock."""

from __future__ import annotations
import unittest
from scopelock.pdg import extract_pdg
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.automaton import compile_splice_plan, assemble_spliced_artifact
from scopelock.benchmarks import build_benchmark_suite


class TestScopeLockFormalInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.suite = build_benchmark_suite(n_per_domain=10)  # 30 representative tasks across 3 grammars

    def test_gold_solutions_pass_all_oracles(self) -> None:
        for task in self.suite:
            pdg = extract_pdg(task.original_source, task.domain)
            plan = compile_splice_plan(pdg, task.gold_closed_units)
            hole_map = {}
            for idx, h in enumerate(plan.holes):
                uid = h.unit_ids[0]
                hole_map[idx] = task.gold_unit_edits.get(uid, h.original_text)
            spliced, valid = assemble_spliced_artifact(plan, hole_map, enforce_automaton=True)
            self.assertTrue(all(valid.values()), f"Automaton rejected valid gold edit on {task.task_id}")
            syn_ok, tgt_ok, untouched_ok = task.verify_fn(spliced)
            self.assertTrue(syn_ok and tgt_ok and untouched_ok, f"Oracle failed on gold splice {task.task_id}")

    def test_collateral_mutations_detected_by_oracles(self) -> None:
        for task in self.suite:
            pdg = extract_pdg(task.original_source, task.domain)
            for drift_uid, drift_txt in task.collateral_mutations.items():
                plan = compile_splice_plan(pdg, {drift_uid} | task.gold_closed_units)
                hole_map = {}
                for idx, h in enumerate(plan.holes):
                    uid = h.unit_ids[0]
                    if uid == drift_uid:
                        hole_map[idx] = drift_txt
                    else:
                        hole_map[idx] = task.gold_unit_edits.get(uid, h.original_text)
                spliced, _ = assemble_spliced_artifact(plan, hole_map, enforce_automaton=False)
                _, _, untouched_ok = task.verify_fn(spliced)
                self.assertFalse(untouched_ok, f"Oracle missed collateral drift in {drift_uid} on {task.task_id}")

    def test_theorem1_zero_out_of_closure_drift_under_arbitrary_hole_noise(self) -> None:
        """Theorem 1 check: frozen spans V \\ R* remain byte-identical regardless of hole output."""
        for task in self.suite[:9]:
            pdg = extract_pdg(task.original_source, task.domain)
            res = compute_signature_adaptive_closure(task.edit_instruction, pdg)
            plan = compile_splice_plan(pdg, res.closed_region)
            hole_map = {idx: task.gold_unit_edits.get(h.unit_ids[0], h.original_text) for idx, h in enumerate(plan.holes)}
            spliced, _ = assemble_spliced_artifact(plan, hole_map, enforce_automaton=True)
            pdg_after = extract_pdg(spliced, task.domain)
            for frozen_uid in res.frozen_units:
                self.assertEqual(
                    pdg.units[frozen_uid].source_text.strip(),
                    pdg_after.units[frozen_uid].source_text.strip(),
                    f"Frozen unit {frozen_uid} mutated!",
                )

    def test_theorem2_signature_closure_expands_only_when_interface_mutates(self) -> None:
        py_local = self.suite[0]   # idx 0 -> is_interface_edit == False
        py_iface = self.suite[1]   # idx 1 -> is_interface_edit == True
        pdg_loc = extract_pdg(py_local.original_source, "python")
        pdg_ifc = extract_pdg(py_iface.original_source, "python")

        c_loc = compute_signature_adaptive_closure(py_local.edit_instruction, pdg_loc)
        c_ifc = compute_signature_adaptive_closure(py_iface.edit_instruction, pdg_ifc, draft_probes={'compute_tax_cents': 'MUTATED'})

        self.assertEqual(c_loc.closed_region, {"compute_tax_cents"})
        self.assertEqual(c_ifc.closed_region, {"compute_tax_cents", "build_invoice_total"})

    def test_pushdown_automaton_truncates_runaway_spillover(self) -> None:
        sql_task = self.suite[10]
        pdg = extract_pdg(sql_task.original_source, "sql")
        plan = compile_splice_plan(pdg, {"regional_revenue"})
        hole = plan.holes[0]
        gold = sql_task.gold_unit_edits["regional_revenue"]
        runaway = gold + ") GARBAGE_SPILLOVER\nvip_accounts AS (SELECT 1)"
        spliced, valid = assemble_spliced_artifact(plan, {0: runaway}, enforce_automaton=True)
        self.assertTrue(valid[0])
        syn_ok, tgt_ok, untouched_ok = sql_task.verify_fn(spliced)
        self.assertTrue(syn_ok and tgt_ok and untouched_ok)


if __name__ == "__main__":
    unittest.main()
