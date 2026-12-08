"""Checks model-relative minimality against a separate finite truth-table oracle."""
import copy
import importlib.util
import itertools
import random
import unittest
from dataclasses import replace

from scopelock.dependency_constraints import (
    FiniteRepairModel, MandatoryObligation, RepairChoice, RepairObligation,
    feasibility_violations,
)
from scopelock.region_optimizer import (
    certify_mandatory_closure, optimize_region, verify_region_certificate,
)


class RegionOptimizerTests(unittest.TestCase):
    def example(self):
        return FiniteRepairModel(
            units=("api", "adapter", "caller1", "caller2"), seeds=("api",), graph_digest="graph-example",
            repairs=(RepairObligation("api-repair", ("api",), (
                RepairChoice("adapter", ("adapter",), contract_ids=("adapter_preserves_old_calls",)),
                RepairChoice("callers", ("caller1", "caller2"), contract_ids=("callers_match_new_signature",)),
            )),),
            costs={
                "source_bytes": {"api": 10, "adapter": 100, "caller1": 10, "caller2": 10},
                "source_tokens": {"api": 1, "adapter": 20, "caller1": 2, "caller2": 2},
                "risk": {"api": 1, "adapter": 1, "caller1": 10, "caller2": 10},
                "criticality": {"api": 1, "adapter": 20, "caller1": 1, "caller2": 1},
            }, cost_metadata={"risk": {"scale": "integer test weights"}})

    def test_all_five_objectives_choose_declared_cost(self):
        expected = {"units": (("adapter", "api"), 2), "source_bytes": (("api", "caller1", "caller2"), 30),
                    "source_tokens": (("api", "caller1", "caller2"), 5), "risk": (("adapter", "api"), 2),
                    "criticality": (("api", "caller1", "caller2"), 3)}
        for objective, (region, cost) in expected.items():
            with self.subTest(objective=objective):
                result = optimize_region(self.example(), objective)
                self.assertEqual((result.region, result.cost), (region, cost))
                self.assertEqual(result.status, "CERTIFIED_OPTIMAL")
                self.assertTrue(verify_region_certificate(self.example(), result.certificate)["valid"])

    def test_roundtrip_is_canonical_and_preserves_contract_witness(self):
        model = self.example()
        restored = FiniteRepairModel.from_dict(model.to_dict())
        self.assertEqual(model.model_digest, restored.model_digest)
        result = optimize_region(restored)
        self.assertEqual(result.certificate["selected_alternatives"][0]["contract_ids"],
                         ["adapter_preserves_old_calls"])
        self.assertIn("realized_repair_contracts", result.certificate["scope"])

    def test_long_chain_cycle_and_disconnected_component(self):
        units = tuple("u" + str(i) for i in range(150)) + ("disconnected",)
        edges = tuple(MandatoryObligation("e" + str(i), "u" + str(i), "u" + str(i + 1)) for i in range(149))
        edges += (MandatoryObligation("cycle", "u149", "u25"),)
        model = FiniteRepairModel(units, ("u0",), edges)
        certificate = certify_mandatory_closure(model)
        self.assertEqual(len(certificate["selected_units"]), 150)
        self.assertNotIn("disconnected", certificate["selected_units"])
        self.assertEqual(len(certificate["witness_paths"]["u149"]), 149)
        self.assertTrue(verify_region_certificate(model, certificate)["valid"])

    def test_level_a_explicitly_does_not_certify_alternative_feasibility(self):
        model = self.example()
        certificate = certify_mandatory_closure(model)
        self.assertEqual(certificate["selected_units"], ["api"])
        self.assertEqual(certificate["full_model_violations"], ["repair:api-repair"])
        self.assertTrue(verify_region_certificate(model, certificate)["valid"])

    def test_empty_and_optional_trigger_and_inactive_edge(self):
        model = FiniteRepairModel(("a", "b", "c"), (),
            mandatory=(MandatoryObligation("inactive", "a", "c", active=False),),
            repairs=(RepairObligation("always", (), (RepairChoice("a", ("a",)),)),
                     RepairObligation("optional", ("b",), ())))
        result = optimize_region(model)
        self.assertEqual(result.region, ("a",))
        self.assertTrue(verify_region_certificate(model, result.certificate)["valid"])

    def test_infeasibility_and_negative_choice_constraint(self):
        model = FiniteRepairModel(("a", "b"), ("a",), forbidden=("b",),
            repairs=(RepairObligation("r", ("a",), (RepairChoice("b", ("b",)),)),))
        result = optimize_region(model)
        self.assertFalse(result.feasible)
        self.assertEqual(result.status, "CERTIFIED_INFEASIBLE")
        self.assertTrue(verify_region_certificate(model, result.certificate)["valid"])
        model2 = FiniteRepairModel(("a", "b"), ("a",),
            repairs=(RepairObligation("r", ("a",), (RepairChoice("keep-b-frozen", ("a",), ("b",)),)),))
        self.assertEqual(optimize_region(model2).region, ("a",))
        self.assertTrue(feasibility_violations(model2, ("a", "b")))

    def test_deterministic_tie_break_and_zero_cost(self):
        model = FiniteRepairModel(("z", "b", "a"), ("z",),
            repairs=(RepairObligation("choice", ("z",), (RepairChoice("b", ("b",)), RepairChoice("a", ("a",)))),),
            costs={"risk": {"z": 0, "b": 0, "a": 0}})
        result = optimize_region(model, "risk")
        self.assertEqual(result.region, ("a", "z"))
        self.assertTrue(verify_region_certificate(model, result.certificate)["valid"])
        self.assertEqual(result.certificate["optimization"]["tie_break"],
                         ["minimum_unit_count", "lexicographic_sorted_unit_ids"])

    def test_small_random_models_match_independent_truth_table(self):
        rng = random.Random(7391)
        for trial in range(70):
            units = tuple("u" + str(i) for i in range(rng.randrange(1, 8)))
            edges = tuple(MandatoryObligation(f"e{i}", rng.choice(units), rng.choice(units), active=rng.random() < .8)
                          for i in range(rng.randrange(8)))
            repairs = tuple(RepairObligation(f"r{i}", tuple(rng.sample(units, rng.randrange(min(2, len(units)) + 1))),
                tuple(RepairChoice(f"c{j}", tuple(rng.sample(units, rng.randrange(min(3, len(units)) + 1))),
                                   tuple(rng.sample(units, rng.randrange(min(2, len(units)) + 1))))
                      for j in range(rng.randrange(4)))) for i in range(rng.randrange(4)))
            seeds = tuple(rng.sample(units, rng.randrange(min(2, len(units)) + 1)))
            forbidden = tuple(rng.sample(units, rng.randrange(min(2, len(units)) + 1)))
            weights = {u: rng.randrange(5) for u in units}
            model = FiniteRepairModel(units, seeds, edges, repairs, forbidden, {"risk": weights})
            def truth(selection):
                values = dict(zip(units, selection))
                if not all(values[u] for u in seeds) or any(values[u] for u in forbidden): return False
                if not all(not e.active or not values[e.source] or values[e.target] for e in edges): return False
                return all(not r.active or not all(values[u] for u in r.trigger_units) or any(
                    all(values[u] for u in c.required_units) and not any(values[u] for u in c.forbidden_units)
                    for c in r.choices) for r in repairs)
            candidates = []
            for bits in itertools.product((False, True), repeat=len(units)):
                if truth(bits):
                    selected = tuple(sorted(u for u, bit in zip(units, bits) if bit))
                    candidates.append((sum(weights[u] for u in selected), len(selected), selected))
            expected = min(candidates) if candidates else None
            result = optimize_region(model, "risk")
            with self.subTest(trial=trial):
                self.assertEqual(result.feasible, expected is not None)
                if expected is not None: self.assertEqual((result.cost, len(result.region), result.region), expected)
                self.assertTrue(verify_region_certificate(model, result.certificate)["valid"])

    def test_tampering_is_rejected(self):
        model = self.example()
        certificate = optimize_region(model).certificate
        mutations = []
        c = copy.deepcopy(certificate); c["optimization"]["cost"] = 0; mutations.append(c)
        c = copy.deepcopy(certificate); c["model_digest"] = "tampered"; mutations.append(c)
        c = copy.deepcopy(certificate); c["graph_digest"] = "tampered"; mutations.append(c)
        c = copy.deepcopy(certificate); c["evidence"]["checked_subsets"] -= 1; mutations.append(c)
        c = copy.deepcopy(certificate); c["selected_alternatives"][0]["contract_ids"] = []; mutations.append(c)
        c = copy.deepcopy(certificate); c["selected_units"] = ["api"]; mutations.append(c)
        c = copy.deepcopy(certificate); c["evidence"]["kind"] = "solver_said_unsat"; mutations.append(c)
        c = copy.deepcopy(certificate); c["activated_obligations"] = []; mutations.append(c)
        c = copy.deepcopy(certificate); c["witness_paths"] = {}; mutations.append(c)
        for i, broken in enumerate(mutations):
            with self.subTest(mutation=i): self.assertFalse(verify_region_certificate(model, broken)["valid"])
        changed = replace(model, mandatory=(MandatoryObligation("added", "api", "caller1"),))
        self.assertFalse(verify_region_certificate(changed, certificate)["valid"])

    def test_valid_but_nonminimal_region_cannot_fake_optimality(self):
        model = self.example()
        result = optimize_region(model, "source_bytes")
        c = copy.deepcopy(result.certificate)
        c["optimization"] = {"objective": "units", "cost": 3,
                             "tie_break": ["minimum_unit_count", "lexicographic_sorted_unit_ids"]}
        checked = verify_region_certificate(model, c)
        self.assertFalse(checked["valid"])
        self.assertIn("a better feasible region exists", checked["errors"])

    def test_model_rejects_invalid_identifiers_costs_and_missing_objective(self):
        with self.assertRaises(ValueError): FiniteRepairModel(("a", "a"), ())
        with self.assertRaises(ValueError): FiniteRepairModel(("a",), ("missing",))
        with self.assertRaises(ValueError): FiniteRepairModel(("a",), (), costs={"risk": {"a": -1}})
        with self.assertRaises(ValueError): FiniteRepairModel(("a",), (), costs={"risk": {"a": .1}})
        with self.assertRaises(ValueError): FiniteRepairModel(("a",), (), costs={"units": {"a": 2}})
        with self.assertRaises(ValueError): optimize_region(FiniteRepairModel(("a",), ()), "source_tokens")

    @unittest.skipUnless(importlib.util.find_spec("z3"), "z3-solver not installed")
    def test_large_solver_result_is_only_feasible(self):
        model = FiniteRepairModel(tuple("u" + str(i) for i in range(22)), ("u0",),
            mandatory=(MandatoryObligation("e", "u0", "u1"),))
        result = optimize_region(model)
        self.assertEqual(result.status, "FEASIBLE")
        self.assertTrue(verify_region_certificate(model, result.certificate)["valid"])
        broken = copy.deepcopy(result.certificate); broken["status"] = "CERTIFIED_OPTIMAL"
        self.assertFalse(verify_region_certificate(model, broken)["valid"])
        unsat = replace(model, forbidden=("u1",))
        abstained = optimize_region(unsat)
        self.assertEqual(abstained.status, "UNKNOWN")
        self.assertFalse(abstained.feasible)


if __name__ == "__main__":
    unittest.main()
