"""Independent adversarial review regressions, separate from component authors.

These are finite implementation checks, not external replication or LLM results.
"""
import ast
import copy
import hashlib
import importlib.util
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from scopelock.adaptive_closure import FiniteRepairCatalog, catalog_scope_checker
from scopelock.automaton import assemble_strict_spliced_artifact, compile_splice_plan
from scopelock.certificates import create_edit_certificate, text_digest
from scopelock.counterexamples import Counterexample
from scopelock.dependency_constraints import (
    FiniteRepairModel, MandatoryObligation, RepairChoice, RepairObligation,
)
from scopelock.experiments.common import digest
from scopelock.experiments.protocol import freeze_protocol
from scopelock.experiments.public_data import load_evaluator_row, model_view
from scopelock.experiments.statistics import analyze_grid
from scopelock.pdg import extract_pdg
from scopelock.pipeline import run_proof_carrying_edit
from scopelock.region_optimizer import optimize_region, verify_region_certificate
from scopelock.semantic_contracts import verify_contracts
from scopelock.verifier import verify_edit_certificate


class IndependentAuditTests(unittest.TestCase):
    source = 'def f(x):\n    return x\n\ndef stable(x):\n    return x\n'

    def certificate_fixture(self, spec_patch=None):
        graph = extract_pdg(self.source, 'python')
        model = FiniteRepairModel(tuple(graph.units), ('f',), graph_digest=graph.digest(),
            costs={'source_bytes': {u: len(v.source_text.encode()) for u, v in graph.units.items()}})
        optimum = optimize_region(model)
        contracts = [
            {'id': 'target', 'role': 'target', 'kind': 'python_smt_property', 'unit': 'f',
             'inputs': {'x': {'type': 'int', 'min': -3, 'max': 3}}, 'postcondition': 'result == x'},
            {'id': 'keep', 'role': 'preservation', 'kind': 'python_smt_equivalence', 'unit': 'stable',
             'inputs': {'x': {'type': 'int', 'min': -3, 'max': 3}}},
        ]
        spec = {'contracts': contracts, 'mandatory_seeds': ['f'], 'region_model': model.to_dict()}
        spec.update(spec_patch or {})
        cert = create_edit_certificate(self.source, self.source, 'Keep f unchanged', 'python', ['f'],
                                       optimum.region, model, optimum.certificate, contracts, expected_spec=spec)
        return spec, cert

    def check(self, spec, cert, edited=None):
        return verify_edit_certificate(cert, self.source, edited or self.source, 'Keep f unchanged',
                                       expected_spec=spec)

    def test_finite_optimizer_matches_systematic_independent_oracle(self):
        units = ('a', 'b', 'c')
        pairs = (('a', 'b'), ('b', 'c'), ('c', 'a'))
        checked = 0
        for edge_bits, seed_bits, zero_weight in itertools.product(range(8), range(8), (False, True)):
            edges = tuple(MandatoryObligation('edge' + str(i), *pair)
                          for i, pair in enumerate(pairs) if edge_bits & (1 << i))
            seeds = tuple(u for i, u in enumerate(units) if seed_bits & (1 << i))
            weights = {'a': 0 if zero_weight else 7, 'b': 2, 'c': 3}
            repair = RepairObligation('alternative', ('a',), (
                RepairChoice('b-and-not-c', ('b',), ('c',)), RepairChoice('c-only', ('c',))))
            model = FiniteRepairModel(units, seeds, edges, (repair,), costs={'risk': weights})
            allowed = []
            for assignment in itertools.product((False, True), repeat=3):
                values = dict(zip(units, assignment))
                if not all(values[s] for s in seeds):
                    continue
                if any(values[e.source] and not values[e.target] for e in edges):
                    continue
                if values['a'] and not ((values['b'] and not values['c']) or values['c']):
                    continue
                selected = tuple(u for u in units if values[u])
                allowed.append((sum(weights[u] for u in selected), len(selected), selected))
            result = optimize_region(model, 'risk')
            expected = min(allowed) if allowed else None
            self.assertEqual(result.feasible, expected is not None)
            if expected is not None:
                self.assertEqual((result.cost, len(result.region), result.region), expected)
            self.assertTrue(verify_region_certificate(model, result.certificate)['valid'])
            checked += 1
        self.assertEqual(checked, 128)

    def test_certificate_corruption_cannot_rewrite_authority(self):
        spec, cert = self.certificate_fixture()
        self.assertTrue(self.check(spec, cert)['accepted'])
        mutations = [
            lambda c: c['dependency_graph'].update(complete_for_fragment=False),
            lambda c: c['region_model'].update(seeds=[]),
            lambda c: c['minimum_cost_evidence']['evidence'].update(feasible_subsets=999),
            lambda c: c['minimum_cost_evidence']['optimization'].update(cost=0),
            lambda c: c['contracts'][0].update(postcondition='True'),
            lambda c: c.update(unit_replacements={'f': 'def f(x):\n    return x + 1\n'}),
            lambda c: c['verification']['target'].update(status='TESTED'),
        ]
        for mutate in mutations:
            broken = copy.deepcopy(cert)
            mutate(broken)
            with self.subTest(mutation=mutate):
                self.assertFalse(self.check(spec, broken)['accepted'])

    def test_external_domain_is_normative(self):
        spec, cert = self.certificate_fixture({'domain': 'sql'})
        self.assertFalse(self.check(spec, cert)['accepted'])

    def test_external_objective_is_normative(self):
        spec, cert = self.certificate_fixture({'objective': 'source_bytes'})
        self.assertFalse(self.check(spec, cert)['accepted'])

    def test_invalid_python_scope_cannot_get_full_certificate(self):
        spec, cert = self.certificate_fixture()
        edited = self.source.replace('def f(x):\n    return x\n',
                                     'def f(x):\n    return x\n    nonlocal y\n')
        # Match every ordinary byte/replacement field, so a stale hash is not
        # what rejects this previously accepted compiler-invalid artifact.
        cert['edited_artifact_sha256'] = text_digest(edited)
        cert['unit_replacements']['f'] = 'def f(x):\n    return x\n    nonlocal y\n'
        cert['actual_changed_units'] = ['f']
        with self.assertRaises(SyntaxError):
            compile(edited, '<independent-audit>', 'exec')
        self.assertFalse(self.check(spec, cert, edited)['accepted'])

    def test_unreachable_generator_and_local_binding_are_not_scalar_proofs(self):
        contract = {'id': 'scope', 'role': 'target', 'kind': 'python_smt_property', 'unit': 'f',
                    'inputs': {'x': {'type': 'int', 'min': 0, 'max': 2}}, 'postcondition': 'result == x'}
        sources = ['def f(x):\n    return x\n    yield x\n',
                   'def helper(x):\n    return x\ndef f(x):\n    return helper(x)\n    helper = 3\n']
        for source in sources:
            self.assertNotEqual(verify_contracts(source, source, 'python', [contract])[0].status, 'PROVED')

    def test_symbolic_return_matches_python_on_concrete_integer_domain(self):
        bodies = ['    return x * x - 3 * x + 2\n',
                  '    y = x + 1\n    if y < 0:\n        return -y\n    return y\n',
                  '    if x < 0:\n        x = -x\n    return x + 1\n',
                  '    return (x < 0) or (x == 3)\n']
        for body in bodies:
            source = 'def f(x):\n' + body
            namespace = {}
            exec(compile(source, '<independent-audit-fixture>', 'exec'), namespace)
            for x in range(-4, 5):
                expected = namespace['f'](x)
                contract = {'id': 'concrete', 'role': 'target', 'kind': 'python_smt_property', 'unit': 'f',
                            'inputs': {'x': {'type': 'int', 'min': x, 'max': x}},
                            'postcondition': 'result == ' + repr(expected)}
                self.assertEqual(verify_contracts(source, source, 'python', [contract])[0].status, 'PROVED')

    def test_comprehension_scopes_cannot_silently_hide_global_dependency(self):
        source = 'FLAG = 1\ndef f(xs):\n    return FLAG, [FLAG for FLAG in xs]\n'
        graph = extract_pdg(source, 'python')
        represented = any(e.source == 'FLAG' and e.target == 'f' for e in graph.edges)
        self.assertTrue(represented or graph.unresolved_dependencies)

    def test_global_deletion_is_an_effect(self):
        graph = extract_pdg('state = 1\ndef erase():\n    global state\n    del state\ndef read():\n    return state\n', 'python')
        self.assertTrue(any(e.source == 'erase' and e.target == 'read' for e in graph.edges)
                        or graph.unresolved_dependencies)

    def test_catalog_quantifies_permissions_beyond_actual_changes(self):
        model = FiniteRepairModel(('api', 'caller', 'extra'), ('api',))
        catalog = FiniteRepairCatalog('target', (('small', 'caller only'), ('large', 'api plus extra')),
                                     'Exactly these two candidates form this test catalog')
        cex = Counterexample('counterexample', 'engineering_invariant', 'target',
            evidence={'catalog_digest': catalog.catalog_digest}, scope_necessity='proven_model_obligation',
            obligation={'kind': 'mandatory', 'constraint': {'id': 'force-extra', 'source': 'api', 'target': 'extra'}})
        assess = lambda artifact: {'satisfies_contract': True,
                                   'required_units': ['caller'] if artifact == 'caller only' else ['api', 'extra']}
        result = catalog_scope_checker(catalog, assess)(cex, model)
        self.assertFalse(result['valid'], 'The valid small repair is authorized by {api, caller}, without extra')
        corrupted = copy.deepcopy(cex.to_dict())
        corrupted['evidence']['catalog_digest'] = 'forged'
        self.assertFalse(catalog_scope_checker(catalog, assess)(Counterexample.from_dict(corrupted), model)['valid'])

    def test_strict_assembly_does_not_comment_out_frozen_declaration(self):
        original = 'def f(x):\n    return x\ndef stable(x):\n    return x\n'
        plan = compile_splice_plan(extract_pdg(original, 'python'), {'f'})
        with self.assertRaises(ValueError):
            assemble_strict_spliced_artifact(plan, {0: 'def f(x):\n    return x #'})

    def test_strict_assembly_rejects_missing_extra_and_injected_holes(self):
        plan = compile_splice_plan(extract_pdg(self.source, 'python'), {'f'})
        for edits in ({}, {0: 'def f(x):\n    return x\n', 1: 'unused'},
                      {0: 'def f(x):\n    return x\ndef injected():\n    return 1\n'}):
            with self.assertRaises(ValueError):
                assemble_strict_spliced_artifact(plan, edits)

    @unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'Optional token engine unavailable')
    def test_no_mask_callback_cannot_count_as_constrained_generation(self):
        import xgrammar as xgr
        from scopelock.constrained_decoder import ConstrainedDecoder, ConstrainedGenerationError, GrammarSpec
        info = xgr.TokenizerInfo([b'wholevalid', b'<eos>'], stop_token_ids=[1])
        processor = ConstrainedDecoder(tokenizer_info=info).processor(GrammarSpec('raw', 'root ::= "wholevalid"'), 0)
        with self.assertRaises(ConstrainedGenerationError):
            processor.validate_completion([0])

    @unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'Optional token engine unavailable')
    def test_illegal_high_logit_and_early_eos_are_actually_masked(self):
        import torch
        import xgrammar as xgr
        from scopelock.constrained_decoder import ConstrainedDecoder, GrammarSpec
        info = xgr.TokenizerInfo([b'safe', b'escape', b'<eos>'], stop_token_ids=[2])
        processor = ConstrainedDecoder(tokenizer_info=info).processor(GrammarSpec('raw', 'root ::= "safe"'), 0)
        scores = processor(torch.tensor([[]], dtype=torch.long), torch.tensor([[-9.0, 1e20, 1e20]]))
        self.assertEqual(int(torch.argmax(scores[0])), 0)
        self.assertTrue(torch.isneginf(scores[0, 1:]).all())
        scores = processor(torch.tensor([[0]], dtype=torch.long), torch.tensor([[1e20, 1e20, -9.0]]))
        self.assertEqual(int(torch.argmax(scores[0])), 2)
        result = processor.validate_completion([0, 2])
        self.assertEqual(result['text'], 'safe')
        self.assertEqual(result['mask_invocations'], 2)

    @unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'Optional token engine unavailable')
    def test_hcl_template_directive_cannot_bypass_reference_allowlist(self):
        from scopelock.constrained_decoder import validate_bound_completion
        source = 'resource "terraform_data" "demo" { input = terraform_data.upstream.output }'
        edited = 'resource "terraform_data" "demo" { input = "%{ if terraform_data.secret.output }x%{ endif }" }'
        constraints = {'allowed_resource_references': ['terraform_data.upstream.output'],
                       'allowed_attribute_keys': ['input']}
        self.assertEqual(validate_bound_completion(source, edited, 'iac', ('terraform_data.demo',), constraints)['status'],
                         'VIOLATED')

    @unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'Optional token engine unavailable')
    def test_reconstructed_decoding_evidence_rejects_forged_grammar(self):
        spec, cert = self.certificate_fixture({'decoding_constraints': {'f': {'constraints': {}}}})
        self.assertTrue(self.check(spec, cert)['accepted'])
        cert['decoding'] = {'holes': {'f': {'grammar': {'grammar_sha256': 'forged', 'constraints_sha256': 'forged'}}}}
        self.assertFalse(self.check(spec, cert)['accepted'])

    def test_dataset_model_view_does_not_leak_new_private_fields(self):
        task = {'task_id': 'native', 'domain': 'python', 'original_source': 'pass', 'instruction': 'Fix',
                'gold_source': 'SECRET', 'private_tests': 'SECRET', 'unexpected_oracle': 'SECRET',
                'oracle_ref': {'hidden': 'SECRET'}, 'public_examples': {'input': 'public'}}
        visible = model_view(task)
        self.assertNotIn('SECRET', json.dumps(visible))
        self.assertEqual(visible['public_examples'], {'input': 'public'})

    def test_private_row_handle_binds_native_id_row_and_source_bytes(self):
        raw = b'{"idx": 5, "private_tests": "hidden"}\n'
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            path = cache / 'fixture.jsonl'
            path.write_bytes(raw)
            sources = {'fixture': {'path': 'native.jsonl', 'revision': 'a' * 40,
                                   'sha256': hashlib.sha256(raw).hexdigest()}}
            handle = {'source_name': 'fixture', 'offset': 0, 'length': len(raw), 'native_idx': 5,
                      'row_sha256': hashlib.sha256(raw).hexdigest()}
            self.assertEqual(load_evaluator_row(handle, cache, sources)['idx'], 5)
            for field, value in (('native_idx', 6), ('row_sha256', 'forged')):
                with self.assertRaises(ValueError):
                    load_evaluator_row({**handle, field: value}, cache, sources)
            path.write_bytes(raw.replace(b'hidden', b'forged'))
            with self.assertRaises(ValueError):
                load_evaluator_row(handle, cache, sources)

    def test_hcl_observation_does_not_equate_booleans_with_numbers(self):
        source = 'resource "terraform_data" "demo" { input = true }\n'
        edited = 'resource "terraform_data" "demo" { input = 1 }\n'
        contract = {'id': 'literal_type', 'role': 'preservation', 'kind': 'iac_invariant',
                    'path': ['resource', 0, 'terraform_data', 'demo', 'input']}
        result = verify_contracts(source, edited, 'iac', [contract])[0]
        self.assertEqual(result.status, 'VIOLATED', result.to_dict())
        nested_before = source.replace('true', '{ enabled = [true, false] }')
        nested_after = source.replace('true', '{ enabled = [1, 0] }')
        nested_result = verify_contracts(nested_before, nested_after, 'iac', [contract])[0]
        self.assertEqual(nested_result.status, 'VIOLATED', nested_result.to_dict())
        fractional = source.replace('true', '0.10000000000000000000000000000000001')
        fraction_result = verify_contracts(fractional, fractional, 'iac', [contract])[0]
        self.assertEqual(fraction_result.status, 'UNKNOWN', fraction_result.to_dict())

    def test_pipeline_retries_do_not_expose_private_examples(self):
        spec, _ = self.certificate_fixture({'domain': 'python', 'objective': 'units'})
        spec['contracts'][0] = {'id': 'private_example', 'role': 'target', 'kind': 'python_examples', 'unit': 'f',
                                'cases': [{'args': [937193], 'expected': 937193}]}
        histories = []
        def generate(region, attempt, history):
            histories.append(history)
            self.assertNotIn('937193', repr(history))
            self.assertNotIn('expected_observations', repr(history))
            self.assertNotIn('smt2', repr(history))
            return self.source.replace('return x', 'return 0', 1) if attempt == 1 else self.source
        result = run_proof_carrying_edit(self.source, 'Keep f unchanged', 'python', spec, generate)
        self.assertTrue(result.accepted, result.to_dict())
        self.assertEqual(len(histories), 2)
        self.assertEqual(result.adaptive['refinements'], 0)
        self.assertEqual([a['region'] for a in result.attempts], [['f'], ['f']])

    def test_pipeline_callback_cannot_mutate_authoritative_specification(self):
        spec, _ = self.certificate_fixture({'domain': 'python', 'objective': 'units'})
        def generate(region, attempt, history):
            spec['contracts'][0]['postcondition'] = 'True'
            return self.source.replace('return x', 'return x + 1', 1)
        result = run_proof_carrying_edit(self.source, 'Keep f unchanged', 'python', spec, generate)
        self.assertFalse(result.accepted)
        self.assertEqual(result.adaptive['refinements'], 0)

    def grid_fixture(self):
        protocol = {'frozen': True, 'tasks': [{'task_id': 't', 'dataset': 'fixture', 'group_id': 'program'}],
                    'methods': ['baseline', 'ScopeLock-V2'], 'models': ['model'], 'seeds': [1],
                    'model_configs': [{'name': 'model', 'revision': 'a' * 40, 'tokenizer_revision': 'b' * 40}],
                    'source': {'source_sha256': 'source'}, 'baseline': 'baseline', 'primary_metric': 'target_pass'}
        protocol['protocol_sha256'] = digest(protocol)
        rows = [{'task_id': 't', 'dataset': 'fixture', 'group_id': 'program', 'model': 'model',
                 'revision': 'a' * 40, 'tokenizer_revision': 'b' * 40, 'source_sha256': 'source',
                 'method': method, 'seed': 1, 'protocol_sha256': protocol['protocol_sha256'],
                 'evidence_kind': 'live_model_inference', 'status': 'completed', 'metrics': {'target_pass': True}}
                for method in protocol['methods']]
        return protocol, rows

    def test_failed_or_abstained_rows_cannot_claim_primary_success(self):
        protocol, rows = self.grid_fixture()
        for status in ('failed', 'abstained', 'timeout', 'invalid', 'oracle_error', 'made_up'):
            corrupted = copy.deepcopy(rows)
            corrupted[1]['status'] = status
            with self.assertRaises(ValueError):
                analyze_grid(corrupted, protocol)

    def test_result_metadata_is_bound_to_protocol(self):
        protocol, rows = self.grid_fixture()
        self.assertEqual(analyze_grid(rows, protocol)['comparisons'][0]['attempts'], 1)
        for field in ('revision', 'tokenizer_revision', 'source_sha256', 'group_id', 'protocol_sha256'):
            corrupted = copy.deepcopy(rows)
            corrupted[1][field] = 'forged'
            with self.assertRaises(ValueError):
                analyze_grid(corrupted, protocol)

    def test_main_gate_rejects_only_in_house_comparison(self):
        template = {'frozen': False, 'phase': 'main',
                    'model_configs': [{'name': 'm' + str(i), 'revision': 'a' * 40,
                                       'tokenizer_revision': 'b' * 40} for i in range(3)],
                    'methods': ['base'], 'method_registry': {'base': {'implemented': True, 'kind': 'in_house'}},
                    'baseline': 'base', 'primary_metric': 'target_pass', 'seeds': [1]}
        tasks = [{'task_id': 't', 'dataset': 'fixture', 'group_id': 'g', 'split': 'test', 'eligible': True}]
        review = {'decision': 'PASS_FOR_MAIN', 'blocking_findings': [], 'source_sha256': 'source',
                  'reviewed_components': ['algorithm', 'verification_contracts', 'baseline_implementations']}
        with self.assertRaises(ValueError):
            freeze_protocol(template, tasks, review, {'source_sha256': 'source'}, 'review')


if __name__ == '__main__':
    unittest.main()
