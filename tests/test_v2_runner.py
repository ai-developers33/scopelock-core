"""V2 collector integration with clearly labeled injected test backends."""
import copy
import importlib.util
import json
import time
import unittest
from pathlib import Path

from scopelock.experiments.common import digest, read_jsonl, sha256_file
from scopelock.experiments.live import BudgetError
from scopelock.experiments.protocol import freeze_protocol
from scopelock.experiments.v2_live import (V2HFBackend, extract_source_response, run_attempt,
                                          task_prompt, validate_run_inputs, _generation_token_totals)
from scopelock.pdg import extract_pdg

ROOT = Path(__file__).resolve().parents[1]


class InjectedBackend:
    evidence_kind = 'test_backend_not_live_inference'
    def __init__(self, outputs):
        self.outputs, self.calls, self.starts, self.used_tokens = list(outputs), [], 0, 0
    def start_task(self, seed):
        self.starts += 1
        self.calls, self.used_tokens = [], 0
    def generate(self, prompt, max_tokens, purpose, grammar_spec=None):
        output = self.outputs.pop(0)
        call = {'prompt': prompt, 'purpose': purpose, 'raw_output': output, 'output_tokens': 3,
                'input_tokens': 7, 'status': 'ok', 'token_mask_requested': grammar_spec is not None}
        if grammar_spec is not None:
            call['decoding'] = {'grammar': grammar_spec.to_dict(), 'mask_invocations': 0,
                                'evidence_kind': 'injected_unit_test_backend_no_mask_application_claim'}
        self.used_tokens += 3
        self.calls.append(call)
        return output
    def memory(self):
        return {'peak_allocated_bytes': None, 'peak_reserved_bytes': None}


class ProtocolInputTests(unittest.TestCase):
    def inputs(self):
        tasks = read_jsonl(ROOT / 'data/v2_engineering/tasks.jsonl')
        specs = json.loads((ROOT / 'data/v2_engineering/specs.json').read_text())
        evaluators = json.loads((ROOT / 'data/v2_engineering/evaluators.json').read_text())
        template = json.loads((ROOT / 'configs/v2_pilot.template.json').read_text())
        source = {'source_sha256': 'unit_test_only_source', 'commit': 'unit-test', 'files': {}}
        review = {'decision': 'PASS_FOR_PILOT', 'blocking_findings': [], 'source_sha256': source['source_sha256'],
                  'reviewed_components': ['algorithm', 'verification_contracts', 'baseline_implementations'],
                  'approved_pilot_scope': {'task_ids': [t['task_id'] for t in tasks], 'task_records_sha256': digest(tasks),
                    'template_sha256': digest({**template, 'frozen': False}),
                    'methods': template['methods'], 'seeds': template['seeds'],
                    'model_names': [m['name'] for m in template['model_configs']], 'max_models': 1,
                    **{k: template[k] for k in ('max_generations', 'max_total_new_tokens', 'max_context_tokens',
                                               'specs_sha256', 'evaluators_sha256')}}}
        protocol = freeze_protocol(template, tasks, review, source, digest(review))
        return protocol, tasks, specs, evaluators, review, source
    def validate(self, values):
        protocol, tasks, specs, evaluators, review, source = values
        return validate_run_inputs(protocol, tasks, specs, evaluators, review, source,
                    review_sha256=digest(review), specs_sha256=sha256_file(ROOT / 'data/v2_engineering/specs.json'),
                    evaluators_sha256=sha256_file(ROOT / 'data/v2_engineering/evaluators.json'))
    def test_reviewed_inputs_pass_and_changed_source_fails(self):
        values = self.inputs()
        self.assertTrue(self.validate(values))
        values[-1]['source_sha256'] = 'changed'
        with self.assertRaises(ValueError): self.validate(values)
    def test_rehashing_a_larger_budget_does_not_bypass_review(self):
        values = self.inputs(); protocol = values[0]
        protocol['max_generations'] += 1
        protocol['protocol_sha256'] = digest({k: v for k, v in protocol.items() if k != 'protocol_sha256'})
        with self.assertRaises(ValueError): self.validate(values)
    def test_task_and_evaluator_binding_are_enforced(self):
        values = self.inputs(); values[1][0]['instruction'] += ' changed'
        with self.assertRaises(ValueError): self.validate(values)
        values = self.inputs(); values[0]['evaluators_sha256'] = 'wrong'
        values[0]['protocol_sha256'] = digest({k: v for k, v in values[0].items() if k != 'protocol_sha256'})
        with self.assertRaises(ValueError): self.validate(values)
    def test_public_prompt_is_a_whitelist_and_feedback_is_used(self):
        task = self.inputs()[1][0]
        task.update(gold_source='SECRET_GOLD', tests='SECRET_TESTS')
        prompt = task_prompt(task, 'localized', 'price', ({'event': 'validation', 'validation': {
            'counterexamples': [{'category': 'observable_behavior_change', 'evidence': 'SECRET_EXPECTED'}]}},))
        self.assertIn('observable_behavior_change', prompt)
        for secret in ('SECRET_GOLD', 'SECRET_TESTS', 'SECRET_EXPECTED'):
            self.assertNotIn(secret, prompt)
    def test_wrapper_extraction_never_repairs_partial_code(self):
        code, label = extract_source_response('```python\ndef f():\n    return 1\n```\n')
        self.assertEqual(code, 'def f():\n    return 1\n')
        self.assertEqual(label, 'single_complete_markdown_wrapper')
        with self.assertRaises(ValueError): extract_source_response('```python\ndef f():\n')


@unittest.skipUnless(importlib.util.find_spec('xgrammar'), 'Install decoder dependencies for integrated V2 collector checks')
class LiveAttemptIntegrationTests(unittest.TestCase):
    def fixture(self):
        protocol, tasks, specs, evaluators, _, source = ProtocolInputTests().inputs()
        task = next(t for t in tasks if t['task_id'] == 'payment_optional_fee')
        spec, evaluator = specs[task['spec_ref']], evaluators[task['oracle_ref']]
        reference = evaluator['reference_source']
        hole = extract_pdg(reference, 'python').units['price'].source_text
        return protocol, task, spec, evaluator, protocol['model_configs'][0], source, reference, hole
    def attempt(self, method, outputs, generations=1):
        config, task, spec, evaluator, model, source, reference, hole = self.fixture()
        config['max_generations'] = generations
        backend = InjectedBackend(outputs)
        row = run_attempt(task, spec, evaluator, method, config['seeds'][0], backend,
                          config, model, source['source_sha256'])
        return row, backend
    def test_v2_uses_real_pipeline_and_is_not_labeled_live_with_test_backend(self):
        *_, hole = self.fixture()
        row, backend = self.attempt('ScopeLock-V2', [hole])
        self.assertTrue(row['metrics']['certified_success'], row)
        self.assertEqual(row['status'], 'certified')
        self.assertEqual(row['evidence_kind'], 'test_backend_not_live_inference')
        self.assertIn('pipeline', row)
        self.assertTrue(row['oracle']['target_contracts_identical_to_pipeline'])
        self.assertEqual(row['oracle']['evidence_kind'], 'post_generation_declared_contract_evaluation')
        self.assertEqual(backend.starts, 1)
    def test_grammar_only_correct_candidate_not_penalized_for_its_generation_grammar(self):
        *_, hole = self.fixture()
        row, _ = self.attempt('Grammar-Only-Localized', [hole])
        self.assertEqual(row['status'], 'completed')
        self.assertTrue(row['metrics']['certified_success'], row)
        self.assertIn('generation_holes', row['certificate']['decoding'])
        self.assertNotIn('holes', row['certificate']['decoding'])
    def test_full_regeneration_functional_success_can_have_collateral_failure(self):
        *_, reference, hole = self.fixture()
        candidate = reference.replace('def receipt(amount):\n    return amount', 'def receipt(amount):\n    return amount + 1')
        row, _ = self.attempt('Full-Regen', [candidate])
        self.assertEqual(row['status'], 'completed')
        self.assertTrue(row['metrics']['target_pass'], row)
        self.assertFalse(row['metrics']['joint_success'])
        self.assertFalse(row['metrics']['certified_success'])
    def test_abstention_keeps_true_candidate_quality_separate_from_end_to_end(self):
        *_, hole = self.fixture()
        row, _ = self.attempt('ScopeLock-V2', [hole.replace('fee=5', 'fee=8')])
        self.assertEqual(row['status'], 'abstained')
        self.assertFalse(row['metrics']['target_pass'])
        self.assertTrue(row['candidate_metrics']['target_pass'], row)
    def test_candidate_retry_does_not_reset_aggregate_budget_or_leak_tests(self):
        *_, hole = self.fixture()
        row, backend = self.attempt('ScopeLock-V2', [hole.replace('amount + fee', 'amount - fee'), hole], generations=2)
        self.assertTrue(row['metrics']['target_pass'], row)
        self.assertEqual(backend.starts, 1)
        self.assertEqual(backend.used_tokens, 6)
        self.assertEqual(len(row['calls']), 2)
        self.assertIn('observable_behavior_change', row['calls'][1]['prompt'])
        self.assertNotIn('counterexample_inputs', row['calls'][1]['prompt'])
    def test_invalid_generation_keeps_raw_call_and_failure_denominator(self):
        row, _ = self.attempt('ScopeLock-V2', ['def price('])
        self.assertEqual(row['status'], 'abstained')
        self.assertFalse(row['metrics']['target_pass'])
        self.assertEqual(row['calls'][0]['raw_output'], 'def price(')
    def test_all_three_engineering_domains_reach_independent_verification(self):
        config, tasks, specs, evaluators, _, source = ProtocolInputTests().inputs()
        for task in tasks:
            with self.subTest(domain=task['domain']):
                spec, evaluator = specs[task['spec_ref']], evaluators[task['oracle_ref']]
                reference_graph = extract_pdg(evaluator['reference_source'], task['domain'], context=spec.get('graph_context', {}))
                outputs = [reference_graph.units[u].source_text for u in sorted(spec['mandatory_seeds'])]
                row = run_attempt(task, spec, evaluator, 'ScopeLock-V2', config['seeds'][0], InjectedBackend(outputs),
                                  config, config['model_configs'][0], source['source_sha256'])
                self.assertTrue(row['verification']['accepted'], row)
                self.assertTrue(row['metrics']['target_pass'], row)
                self.assertEqual(row['evidence_kind'], 'test_backend_not_live_inference')
    def test_generation_exception_charges_reserved_token_cap(self):
        import torch
        class Tokenizer:
            eos_token_id = 3
            def apply_chat_template(self, *args, **kwargs): return 'prompt'
            def __call__(self, *args, **kwargs): return {'input_ids': torch.tensor([[1]])}
        class Model:
            device = 'cpu'
            calls = 0
            def generate(self, **kwargs):
                self.calls += 1
                raise RuntimeError('injected error after generation started')
        backend = object.__new__(V2HFBackend)
        backend.config = {'max_total_new_tokens': 4, 'max_context_tokens': 64}
        backend.tokenizer, backend.model, backend.torch = Tokenizer(), Model(), torch
        backend.calls, backend.used_tokens, backend.deadline = [], 0, time.monotonic() + 30
        backend.sync = lambda: None
        with self.assertRaises(RuntimeError): backend.generate('prompt', 4, 'test')
        self.assertEqual(backend.used_tokens, 4)
        with self.assertRaises(BudgetError): backend.generate('prompt', 4, 'retry')
        self.assertEqual(backend.model.calls, 1)
        self.assertEqual(backend.calls[0]['budget_accounting'], 'conservative_full_cap_after_generation_exception')
        totals = _generation_token_totals(backend.calls)
        self.assertIsNone(totals['output_tokens'])
        self.assertEqual(totals['observed_output_tokens'], 0)
        self.assertEqual(totals['budget_charged_tokens'], 4)
        self.assertEqual(totals['output_token_count_status'], 'incomplete_lower_bound_only')
        partial = _generation_token_totals([
            {'output_tokens': 3},
            {'budget_accounting': 'conservative_full_cap_after_generation_exception',
             'charged_generation_tokens': 4, 'observed_partial_token_ids': [1, 2]}])
        self.assertIsNone(partial['output_tokens'])
        self.assertEqual(partial['observed_output_tokens'], 5)
        self.assertEqual(partial['budget_charged_tokens'], 7)


if __name__ == '__main__':
    unittest.main()
