"""Adversarial checks of reported evidence and restricted semantic guarantees."""
import copy
import importlib.util
import json
import unittest

from scopelock.certificates import create_edit_certificate
from scopelock.dependency_constraints import FiniteRepairModel, MandatoryObligation, RepairChoice, RepairObligation
from scopelock.pdg import extract_pdg
from scopelock.region_optimizer import optimize_region
from scopelock.semantic_contracts import verify_contracts
from scopelock.verifier import verify_edit_certificate


class SemanticVerificationTests(unittest.TestCase):
    original = 'def price(amount):\n    return amount + 5\n\ndef quote(amount):\n    return price(amount)\n\ndef receipt(amount):\n    return amount\n'
    edited = original.replace('def price(amount):\n    return amount + 5', 'def price(amount, fee=5):\n    return amount + fee')
    domains = {'amount': {'type': 'int', 'min': -100, 'max': 100}}

    def test_default_adapter_preserves_protected_return_value(self):
        contracts = [{'id': 'quote_unchanged', 'kind': 'python_smt_equivalence', 'role': 'preservation',
                      'unit': 'quote', 'inputs': self.domains},
                     {'id': 'new_price', 'kind': 'python_smt_property', 'role': 'target', 'unit': 'price',
                      'inputs': {**self.domains, 'fee': {'type': 'int', 'min': -10, 'max': 10}},
                      'postcondition': 'result == amount + fee'}]
        results = verify_contracts(self.original, self.edited, 'python', contracts)
        self.assertEqual([r.status for r in results], ['PROVED', 'PROVED'])

    def test_unchanged_protected_bytes_can_change_behavior(self):
        wrong = self.original.replace('amount + 5', 'amount + 6')
        result = verify_contracts(self.original, wrong, 'python', [
            {'id': 'quote', 'kind': 'python_smt_equivalence', 'role': 'preservation', 'unit': 'quote', 'inputs': self.domains}])[0]
        self.assertEqual(result.status, 'VIOLATED')
        self.assertEqual(result.counterexamples[0]['scope_necessity'], 'candidate_specific')

    def test_mutable_state_reflection_float_and_recursion_are_unknown(self):
        bad = ['state = 1\ndef f(x):\n    return x + state\n',
               'def f(x):\n    return eval("x")\n', 'def f(x):\n    return x + 0.5\n',
               'def f(x):\n    return f(x)\n',
               'def f(x):\n    return x\ndef g(f):\n    return f(1)\n']
        for source in bad:
            unit = 'g' if 'def g' in source else 'f'
            argument = 'f' if unit == 'g' else 'x'
            with self.subTest(source=source):
                result = verify_contracts(source, source, 'python', [{'id': 'c', 'kind': 'python_smt_equivalence',
                    'role': 'preservation', 'unit': unit, 'inputs': {argument: {'type': 'int', 'min': 0, 'max': 2}}}])[0]
                self.assertEqual(result.status, 'UNKNOWN')

    def test_bounded_conditional_integer_proof_and_counterexample(self):
        source = 'def absolute(x):\n    if x < 0:\n        return -x\n    return x\n'
        c = {'id': 'abs', 'kind': 'python_smt_property', 'role': 'target', 'unit': 'absolute',
             'inputs': {'x': {'type': 'int', 'min': -20, 'max': 20}}, 'postcondition': 'result >= 0'}
        self.assertEqual(verify_contracts(source, source, 'python', [c])[0].status, 'PROVED')
        self.assertEqual(verify_contracts(source, source.replace('return -x', 'return x'), 'python', [c])[0].status, 'VIOLATED')

    def test_unreachable_syntax_still_affects_python_scope_and_generator_kind(self):
        sources = ['def f(x):\n    return x\n    nonlocal y\n',
                   'def helper(x):\n    return x\ndef f(x):\n    return helper(x)\n    global helper\n',
                   'def f(x):\n    return x\n    yield x\n',
                   'def helper(x):\n    return x\ndef f(x):\n    return helper(x)\n    helper = 3\n']
        contract = {'id': 'scope', 'kind': 'python_smt_property', 'role': 'target', 'unit': 'f',
                    'inputs': {'x': {'type': 'int', 'min': 0, 'max': 2}}, 'postcondition': 'result == x'}
        for source in sources:
            with self.subTest(source=source):
                self.assertEqual(verify_contracts(source, source, 'python', [contract])[0].status, 'UNKNOWN')

    def test_finite_examples_are_only_tested(self):
        c = {'id': 'examples', 'kind': 'python_examples', 'role': 'target', 'unit': 'receipt',
             'cases': [{'args': [3], 'expected': 3}, {'args': [-5], 'expected': -5}]}
        result = verify_contracts(self.original, self.edited, 'python', [c])[0]
        self.assertEqual(result.status, 'TESTED', result.to_dict())
        wrong_type = {**c, 'cases': [{'args': [True], 'expected': 1}]}
        self.assertEqual(verify_contracts(self.original, self.edited, 'python', [wrong_type])[0].status, 'VIOLATED')

    def test_sql_duplicate_null_and_schema_semantics(self):
        fixture = {'setup': 'CREATE TABLE t(x INTEGER); INSERT INTO t VALUES (1),(1),(NULL);'}
        c = {'id': 'sql', 'kind': 'sql_equivalence', 'role': 'preservation', 'fixtures': [fixture], 'ordered': False}
        self.assertEqual(verify_contracts('SELECT x FROM t', 'SELECT x FROM t ORDER BY x', 'sql', [c])[0].status, 'TESTED')
        self.assertEqual(verify_contracts('SELECT x FROM t', 'SELECT DISTINCT x FROM t', 'sql', [c])[0].status, 'VIOLATED')
        self.assertEqual(verify_contracts('SELECT x FROM t', 'SELECT missing FROM t', 'sql', [c])[0].status, 'VIOLATED')

    def test_unrepresentable_python_observations_are_unknown(self):
        source = 'def f(x):\n    return {x}\n'
        contract = {'id': 'set', 'kind': 'python_differential', 'role': 'preservation', 'unit': 'f', 'cases': [{'args': [1]}]}
        self.assertEqual(verify_contracts(source, source, 'python', [contract])[0].status, 'UNKNOWN')

    def test_protected_sql_cte_can_be_observed_separately(self):
        source = 'WITH sales AS (SELECT amount AS gross FROM orders), audit AS (SELECT id AS id FROM audit_log) SELECT gross AS total FROM sales'
        changed = source.replace('amount AS gross', 'amount * 2 AS gross')
        contract = {'id': 'audit', 'kind': 'sql_equivalence', 'role': 'preservation', 'unit': 'audit', 'ordered': False,
                    'fixtures': [{'setup': 'CREATE TABLE orders(amount INTEGER);INSERT INTO orders VALUES(5);CREATE TABLE audit_log(id INTEGER);INSERT INTO audit_log VALUES(9);'}]}
        self.assertEqual(verify_contracts(source, changed, 'sql', [contract])[0].status, 'TESTED')
        self.assertEqual(verify_contracts(source, changed, 'sql', [{**contract, 'unit': 'final_select'}])[0].status, 'VIOLATED')

    def test_iac_literal_invariants_and_unresolved_expression(self):
        source = 'resource "terraform_data" "service" { input = 443 }'
        c = {'id': 'port', 'kind': 'iac_invariant', 'role': 'preservation',
             'path': ['resource', 0, 'terraform_data', 'service', 'input']}
        self.assertEqual(verify_contracts(source, source, 'iac', [c])[0].status, 'TESTED')
        self.assertEqual(verify_contracts(source, source.replace('443', '80'), 'iac', [c])[0].status, 'VIOLATED')
        self.assertEqual(verify_contracts(source, source.replace('443', 'var.port'), 'iac', [c])[0].status, 'UNKNOWN')


class CertificateTests(unittest.TestCase):
    def fixture(self, include_repair_contract=True):
        original, edited = SemanticVerificationTests.original, SemanticVerificationTests.edited
        graph = extract_pdg(original, 'python')
        contracts = [{'id': 'quote_unchanged', 'kind': 'python_smt_equivalence', 'role': 'preservation',
                      'unit': 'quote', 'inputs': SemanticVerificationTests.domains},
                     {'id': 'receipt_unchanged', 'kind': 'python_smt_equivalence', 'role': 'preservation',
                      'unit': 'receipt', 'inputs': SemanticVerificationTests.domains},
                     {'id': 'new_price', 'kind': 'python_smt_property', 'role': 'target', 'unit': 'price',
                      'inputs': {**SemanticVerificationTests.domains, 'fee': {'type': 'int', 'min': -10, 'max': 10}},
                      'postcondition': 'result == amount + fee'}]
        repair = RepairObligation('call_compatibility', ('price',), (
            RepairChoice('adapter', ('price',), contract_ids=('quote_unchanged',) if include_repair_contract else ()),
            RepairChoice('update_caller', ('price', 'quote'), contract_ids=('quote_unchanged',))))
        model = FiniteRepairModel(tuple(graph.units), ('price',), repairs=(repair,), graph_digest=graph.digest(),
                                  assumptions=('Compatibility alternatives are externally declared; quote contract must be checked.',))
        optimum = optimize_region(model)
        spec = {'contracts': contracts, 'mandatory_seeds': ['price'], 'region_model': model.to_dict(),
                'graph_context': {}, 'dependency_conditions': {}}
        instruction = 'Add an optional fee parameter to price, preserving quote and receipt.'
        cert = create_edit_certificate(original, edited, instruction, 'python', ['price'], optimum.region,
                                       model, optimum.certificate, contracts, expected_spec=spec)
        return original, edited, instruction, spec, cert

    def check(self, fixture, cert=None, edited=None, spec=None):
        original, new, instruction, expected, created = fixture
        return verify_edit_certificate(cert if cert is not None else created, original,
                                       edited if edited is not None else new, instruction,
                                       expected_spec=spec if spec is not None else expected)

    def test_certificate_roundtrip_and_realized_alternative(self):
        fixture = self.fixture()
        report = self.check(fixture, cert=json.loads(json.dumps(fixture[-1])))
        self.assertTrue(report['accepted'], report)
        self.assertEqual(report['status'], 'CERTIFIED_MODEL_RELATIVE')
        self.assertEqual(report['verification']['realized_repairs']['status'], 'PROVED')

    def test_alternative_without_realization_contract_is_unknown(self):
        report = self.check(self.fixture(False))
        self.assertFalse(report['accepted'])
        self.assertEqual(report['status'], 'PARTIAL_UNKNOWN')

    def test_corruptions_are_rejected(self):
        fixture = self.fixture()
        mutators = [lambda c: c.update(original_artifact_sha256='0' * 64),
                    lambda c: c['dependency_graph']['edges'].clear(),
                    lambda c: c['minimum_cost_evidence']['optimization'].update(cost=0),
                    lambda c: c['protected_source_spans'][0].update(sha256='bad'),
                    lambda c: c['verification']['semantic'].update(status='TESTED'),
                    lambda c: c.update(mandatory_seeds=[]),
                    lambda c: c.update(contracts=[]),
                    lambda c: c.update(final_certification_status='CERTIFIED_GLOBAL_SEMANTIC_MINIMUM')]
        for mutate in mutators:
            cert = copy.deepcopy(fixture[-1]); mutate(cert)
            with self.subTest(mutator=mutate):
                self.assertFalse(self.check(fixture, cert=cert)['accepted'])

    def test_recomputed_digests_do_not_authorize_frozen_modification(self):
        from scopelock.certificates import text_digest
        fixture = self.fixture()
        cert = copy.deepcopy(fixture[-1])
        edited = fixture[1].replace('return amount\n', 'return amount + 1\n')
        cert['edited_artifact_sha256'] = text_digest(edited)
        report = self.check(fixture, cert=cert, edited=edited)
        self.assertEqual(report['verification']['structural']['status'], 'VIOLATED')
        self.assertFalse(report['accepted'])

    def test_certificate_without_external_spec_is_not_authority(self):
        original, edited, instruction, _, cert = self.fixture()
        report = verify_edit_certificate(cert, original, edited, instruction)
        self.assertFalse(report['accepted'])

    def test_omitted_dependencies_without_explicit_model_are_rejected(self):
        fixture = self.fixture()
        spec = copy.deepcopy(fixture[3]); spec.pop('region_model')
        cert = copy.deepcopy(fixture[-1])
        from scopelock.dependency_constraints import digest
        cert['specification_sha256'] = digest(spec)
        report = self.check(fixture, cert=cert, spec=spec)
        self.assertTrue(any('omits active' in error for error in report['errors']), report)

    def test_malformed_certificate_fails_closed(self):
        fixture = self.fixture()
        for cert in ({}, {'schema': 'scopelock.edit-certificate.v2'}, None):
            report = verify_edit_certificate(cert, fixture[0], fixture[1], fixture[2], expected_spec=fixture[3])
            self.assertFalse(report['accepted'])

    def test_external_domain_objective_and_unknown_constraints_are_enforced(self):
        from scopelock.dependency_constraints import digest
        fixture = self.fixture()
        for change in ({'domain': 'sql'}, {'objective': 'source_bytes'}, {'unimplemented_security_requirement': True}):
            spec = {**fixture[3], **change}
            cert = copy.deepcopy(fixture[-1]); cert['specification_sha256'] = digest(spec)
            self.assertFalse(self.check(fixture, cert=cert, spec=spec)['accepted'])

    @unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'Pinned XGrammar environment required')
    def test_external_decoding_constraints_are_reconstructed(self):
        fixture = self.fixture()
        original, edited, instruction, spec, prior = fixture
        for fee, expected in ((5, 'PROVED'), (4, 'VIOLATED')):
            declared = {**spec, 'domain': 'python', 'objective': 'units', 'decoding_constraints': {
                'price': {'constraints': {'python_header': f'def price(amount, fee={fee}):'}, 'grammar_only': False}}}
            cert = create_edit_certificate(original, edited, instruction, 'python', prior['mandatory_seeds'],
                                           prior['authorized_editable_region'], prior['region_model'], prior['minimum_cost_evidence'],
                                           declared['contracts'], expected_spec=declared)
            self.assertEqual(cert['verification']['decoding_membership']['status'], expected)
            if fee == 5:
                self.assertEqual(cert['verification']['history_and_masking']['status'], 'UNKNOWN')
                forged = copy.deepcopy(cert)
                forged['decoding'] = {'holes': {'price': {'grammar': {'grammar_sha256': 'fake', 'constraints_sha256': 'fake'}}}}
                self.assertFalse(verify_edit_certificate(forged, original, edited, instruction, expected_spec=declared)['accepted'])

    def test_unicode_and_crlf_protected_bytes_are_retained(self):
        from scopelock.certificates import protected_spans
        source = '# café\r\ndef f(x):\r\n    return x\r\n\r\ndef g(x):\r\n    return x\r\n'
        graph = extract_pdg(source, 'python')
        spans = protected_spans(source, graph, {'f'})
        self.assertEqual(spans[0]['end_byte'], len('# café\r\n'.encode()))
        self.assertNotEqual(spans[0]['end_char'], spans[0]['end_byte'])


if __name__ == '__main__':
    unittest.main()
