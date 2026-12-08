"""End-to-end finite catalog replay and adversarial authority checks."""
import copy
import unittest

from scopelock.dependency_constraints import FiniteRepairModel
from scopelock.pdg import extract_pdg
from scopelock.pipeline import run_proof_carrying_edit
from scopelock.verifier import verify_edit_certificate


def fixture():
    original = ('def price(amount):\n    return amount + 5\n\n'
                'def quote(amount):\n    return price(amount)\n\n'
                'def receipt(amount):\n    return amount\n')
    bad = original.replace('return amount + 5', 'return amount + 10')
    good = bad.replace('return price(amount)', 'return price(amount) - 5')
    graph = extract_pdg(original, 'python')
    model = FiniteRepairModel(tuple(graph.units), ('price',), graph_digest=graph.digest())
    domains = {'amount': {'type': 'int', 'min': 0, 'max': 100}}
    contracts = [
        {'id': 'quote', 'kind': 'python_smt_equivalence', 'role': 'preservation', 'unit': 'quote', 'inputs': domains},
        {'id': 'receipt', 'kind': 'python_smt_equivalence', 'role': 'preservation', 'unit': 'receipt', 'inputs': domains},
        {'id': 'price', 'kind': 'python_smt_property', 'role': 'target', 'unit': 'price',
         'inputs': domains, 'postcondition': 'result == amount + 10'}]
    spec = {'domain': 'python', 'objective': 'units', 'contracts': contracts,
            'mandatory_seeds': ['price'], 'region_model': model.to_dict(), 'graph_context': {},
            'dependency_conditions': {}, 'refinement_catalogs': [{
                'id': 'quote-repairs', 'contract_id': 'quote', 'enumeration_limit': 16,
                'exhaustive_assumption': 'The finite demonstration repair language contains exactly these two artifacts. This is not exhaustive over Python programs.',
                'candidates': [{'id': 'callee-only', 'artifact': bad}, {'id': 'caller-adjustment', 'artifact': good}],
                'obligation': {'kind': 'mandatory', 'constraint': {'id': 'preserve-quote', 'source': 'price',
                                'target': 'quote', 'provenance': 'Externally declared two-artifact repair catalog'}}}]}
    return original, bad, good, spec


def execute(spec=None, final=None):
    original, bad, good, supplied = fixture()
    regions = []
    def generate(region, attempt, history):
        regions.append(tuple(region))
        # No catalog source, failing source, contract values or SMT queries may
        # enter feedback to the model-facing generator.
        rendered = repr(history)
        assert 'failing_candidate' not in rendered and 'return amount' not in rendered and 'smt2' not in rendered
        return bad if attempt == 1 else final or good
    result = run_proof_carrying_edit(original, 'Increase price by five while preserving quote and receipt.',
                                    'python', spec or supplied, generate, max_generations=2, max_refinements=1)
    return result, regions


class RefinementReplayTests(unittest.TestCase):
    def test_end_to_end_refinement_is_independently_replayed(self):
        result, regions = execute()
        self.assertTrue(result.accepted, result.to_dict())
        self.assertEqual(regions, [('price',), ('price', 'quote')])
        self.assertEqual(result.status, 'CERTIFIED_MODEL_RELATIVE')
        replay = result.verification['verification']['refinement']
        self.assertEqual(replay['refinement_count'], 1)
        self.assertNotEqual(replay['initial_model_digest'], replay['final_model_digest'])
        self.assertTrue(replay['final_catalog_membership_required'])
        self.assertEqual(replay['checks'][0]['proof']['evidence']['satisfying_repair_count'], 1)
        self.assertEqual(result.adaptive['generation_attempts'], 2)

    def test_changed_catalog_authority_is_rejected(self):
        original, _, good, spec = fixture()
        result, _ = execute()
        altered = copy.deepcopy(spec)
        altered['refinement_catalogs'][0]['candidates'][1]['artifact'] = original
        report = verify_edit_certificate(result.certificate, original, good,
                    'Increase price by five while preserving quote and receipt.', expected_spec=altered)
        self.assertFalse(report['accepted'])

    def test_tampered_proof_and_failed_candidate_are_rejected(self):
        original, _, good, spec = fixture()
        result, _ = execute()
        for field in ('proof', 'candidate', 'chain', 'missing', 'status'):
            cert = copy.deepcopy(result.certificate)
            event = next(e for e in cert['counterexample_refinement_history'] if e.get('decision') == 'refine')
            if field == 'proof': event['proof_check']['evidence']['satisfying_repair_count'] = 99
            elif field == 'candidate': event['counterexample']['evidence']['failing_candidate'] = good
            elif field == 'chain': event['next_model_digest'] = '0' * 64
            elif field == 'missing': cert['counterexample_refinement_history'] = []
            else: cert['verification']['refinement']['status'] = 'TESTED'
            with self.subTest(field=field):
                report = verify_edit_certificate(cert, original, good,
                    'Increase price by five while preserving quote and receipt.', expected_spec=spec)
                self.assertFalse(report['accepted'], report)

    def test_final_edit_outside_authorized_catalog_abstains(self):
        _, _, good, _ = fixture()
        result, _ = execute(final=good.replace('price(amount) - 5', 'price(amount) - (5)'))
        self.assertFalse(result.accepted)
        self.assertIn('outside the finite catalog', result.abstention_reason)

    def test_unknown_catalog_candidate_blocks_refinement(self):
        _, _, good, spec = fixture()
        spec['refinement_catalogs'][0]['candidates'].append({
            'id': 'unknown-dynamic', 'artifact': good.replace('return price(amount) - 5', 'return eval("amount")')})
        result, regions = execute(spec=spec)
        self.assertFalse(result.accepted)
        self.assertEqual(regions, [('price',), ('price',)])
        self.assertEqual(result.adaptive['refinements'], 0)

    def test_valid_smaller_catalog_repair_refutes_expansion(self):
        original, _, _, spec = fixture()
        spec['refinement_catalogs'][0]['candidates'].append({'id': 'preserve-original', 'artifact': original})
        result, regions = execute(spec=spec)
        self.assertFalse(result.accepted)
        self.assertEqual(regions, [('price',), ('price',)])
        self.assertEqual(result.adaptive['refinements'], 0)

    def test_zero_refinement_budget_stays_in_initial_region(self):
        original, bad, _, spec = fixture()
        result = run_proof_carrying_edit(original, 'Change price.', 'python', spec, lambda *a: bad,
                                         max_generations=2, max_refinements=0)
        self.assertFalse(result.accepted)
        self.assertEqual(result.adaptive['refinements'], 0)
        self.assertTrue(all(a['region'] == ['price'] for a in result.attempts))

    def test_new_alternative_repair_contract_is_recomputed_during_validation(self):
        _, _, _, spec = fixture()
        spec['contracts'].append({'id': 'repair-realization', 'kind': 'python_smt_property',
            'role': 'repair', 'unit': 'quote', 'inputs': {'amount': {'type': 'int', 'min': 0, 'max': 100}},
            'postcondition': 'result == amount + 6'})
        spec['refinement_catalogs'][0]['obligation'] = {'kind': 'repair', 'constraint': {
            'id': 'preserve-quote', 'trigger_units': ['price'], 'choices': [{
                'id': 'update-quote', 'required_units': ['quote'], 'contract_ids': ['repair-realization']}]}}
        result, regions = execute(spec=spec)
        self.assertEqual(regions, [('price',), ('price', 'quote')])
        self.assertFalse(result.accepted)
        self.assertFalse(result.adaptive['accepted'])
        self.assertEqual(result.adaptive['validation']['evidence']['repairs']['status'], 'VIOLATED')

    def test_finite_test_catalog_predicate_remains_tested(self):
        _, _, _, spec = fixture()
        spec['contracts'][0] = {'id': 'quote', 'kind': 'python_examples', 'role': 'preservation',
                                'unit': 'quote', 'cases': [{'args': [0], 'expected': 5}, {'args': [10], 'expected': 15}]}
        result, _ = execute(spec=spec)
        self.assertTrue(result.accepted, result.to_dict())
        self.assertEqual(result.status, 'VERIFIED_TESTED')
        replay = result.verification['verification']['refinement']
        self.assertEqual(replay['status'], 'TESTED')
        self.assertEqual(replay['checks'][0]['proof']['evidence']['predicate_status'], 'TESTED')


if __name__ == '__main__':
    unittest.main()
