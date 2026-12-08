"""Integrated optimizer -> retry -> contract -> independent certificate checks."""
import unittest

from scopelock.dependency_constraints import FiniteRepairModel, RepairChoice, RepairObligation
from scopelock.pdg import extract_pdg
from scopelock.pipeline import run_proof_carrying_edit


class PipelineTests(unittest.TestCase):
    def fixture(self):
        original = 'def price(amount):\n    return amount + 5\n\ndef quote(amount):\n    return price(amount)\n\ndef receipt(amount):\n    return amount\n'
        reference = original.replace('def price(amount):\n    return amount + 5', 'def price(amount, fee=5):\n    return amount + fee')
        graph = extract_pdg(original, 'python')
        model = FiniteRepairModel(tuple(graph.units), ('price',), repairs=(RepairObligation('compatibility', ('price',), (
            RepairChoice('adapter', ('price',), contract_ids=('quote',)),
            RepairChoice('callers', ('price', 'quote'), contract_ids=('quote',)))),), graph_digest=graph.digest())
        domains = {'amount': {'type': 'int', 'min': 0, 'max': 100}}
        contracts = [{'id': 'quote', 'kind': 'python_smt_equivalence', 'role': 'preservation', 'unit': 'quote', 'inputs': domains},
                     {'id': 'receipt', 'kind': 'python_smt_equivalence', 'role': 'preservation', 'unit': 'receipt', 'inputs': domains},
                     {'id': 'fee', 'kind': 'python_smt_property', 'role': 'target', 'unit': 'price',
                      'inputs': {**domains, 'fee': {'type': 'int', 'min': 0, 'max': 20}}, 'postcondition': 'result == amount + fee'}]
        return original, reference, {'domain': 'python', 'objective': 'units', 'contracts': contracts,
                                    'mandatory_seeds': ['price'], 'region_model': model.to_dict(),
                                    'graph_context': {}, 'dependency_conditions': {}}

    def test_candidate_error_retries_without_unlocking_neighbor(self):
        original, reference, spec = self.fixture()
        regions = []
        def generate(region, attempt, history):
            regions.append(region)
            self.assertNotIn('smt2', repr(history))
            self.assertNotIn('counterexample_inputs', repr(history))
            self.assertNotIn('expected_observations', repr(history))
            return reference.replace('amount + fee', 'amount - fee') if attempt == 1 else reference
        result = run_proof_carrying_edit(original, 'Extend price with an optional fee.', 'python', spec, generate)
        self.assertTrue(result.accepted, result.to_dict())
        self.assertEqual(result.status, 'CERTIFIED_MODEL_RELATIVE')
        self.assertEqual(regions, [('price',), ('price',)])
        self.assertEqual(result.adaptive['refinements'], 0)
        self.assertEqual(len(result.attempts), 2)
        self.assertTrue(result.verification['accepted'])

    def test_repeated_invalid_candidate_explicitly_abstains(self):
        original, reference, spec = self.fixture()
        result = run_proof_carrying_edit(original, 'Extend price.', 'python', spec,
                                        lambda *args: reference.replace('amount + fee', 'amount - fee'))
        self.assertFalse(result.accepted)
        self.assertEqual(result.adaptive['generation_attempts'], 2)
        self.assertIn('Repeated candidate', result.abstention_reason)

    def test_unknown_scope_does_not_silently_unlock_all_units(self):
        original, reference, spec = self.fixture()
        result = run_proof_carrying_edit(original, 'Extend price.', 'python', spec,
                                        lambda *args: reference.replace('def receipt(amount):\n    return amount', 'def receipt(amount):\n    return amount + 1'))
        self.assertFalse(result.accepted)
        self.assertTrue(all(a['region'] == ['price'] for a in result.attempts))

    def test_reference_is_not_a_generator_argument(self):
        original, reference, spec = self.fixture()
        observed = []
        def generate(region, attempt, history):
            observed.append((region, attempt, history))
            self.assertNotIn('reference', repr(history))
            return reference
        result = run_proof_carrying_edit(original, 'Extend price.', 'python', spec, generate)
        self.assertTrue(result.accepted, result.to_dict())
        self.assertEqual(len(observed), 1)


if __name__ == '__main__':
    unittest.main()
