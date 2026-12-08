import copy
import unittest

from scopelock.experiments.common import digest
from scopelock.experiments.protocol import freeze_protocol, validate_frozen_protocol


class ProtocolGateTests(unittest.TestCase):
    def setUp(self):
        self.template = {'frozen': False, 'phase': 'pilot', 'model_configs': [
            {'name': 'fixture', 'revision': 'a' * 40, 'tokenizer_revision': 'b' * 40}],
            'methods': ['base'], 'method_registry': {'base': {'implemented': True, 'kind': 'in_house'}},
            'baseline': 'base', 'primary_metric': 'target_pass', 'seeds': [1], 'max_generations': 1,
            'max_total_new_tokens': 100, 'max_context_tokens': 1000,
            'specs_sha256': 'specs', 'evaluators_sha256': 'evaluators'}
        self.tasks = [{'task_id': 't', 'dataset': 'fixture', 'group_id': 'g', 'split': 'development', 'eligible': True}]
        self.review = {'decision': 'PASS_FOR_PILOT', 'blocking_findings': [], 'source_sha256': 'fixture',
                       'reviewed_components': ['algorithm', 'verification_contracts', 'baseline_implementations'],
                       'approved_pilot_scope': {'task_ids': ['t'], 'task_records_sha256': digest(self.tasks),
                                                'template_sha256': digest(self.template),
                                                'methods': ['base'], 'seeds': [1], 'model_names': ['fixture'], 'max_models': 1,
                                                'max_generations': 1, 'max_total_new_tokens': 100, 'max_context_tokens': 1000,
                                                'specs_sha256': 'specs', 'evaluators_sha256': 'evaluators'}}
        self.source = {'source_sha256': 'fixture'}

    def test_review_bound_freeze(self):
        config = freeze_protocol(self.template, self.tasks, self.review, self.source, 'review-fixture')
        self.assertEqual(config['protocol_sha256'], digest({k: v for k, v in config.items() if k != 'protocol_sha256'}))
        self.assertTrue(config['frozen'])
        self.assertTrue(validate_frozen_protocol(config, self.tasks, self.review, self.source, 'review-fixture'))

    def test_pilot_scope_cannot_be_widened_after_review(self):
        config = freeze_protocol(self.template, self.tasks, self.review, self.source, 'review-fixture')
        config['max_generations'] = 2
        config['protocol_sha256'] = digest({k: v for k, v in config.items() if k != 'protocol_sha256'})
        with self.assertRaises(ValueError):
            validate_frozen_protocol(config, self.tasks, self.review, self.source, 'review-fixture')

    def test_stale_blocked_or_partial_review_rejected(self):
        for patch in [{'decision': 'BLOCKED'}, {'source_sha256': 'stale'}, {'blocking_findings': ['unsound']},
                      {'reviewed_components': ['algorithm']}]:
            with self.assertRaises(ValueError):
                freeze_protocol(self.template, self.tasks, {**self.review, **patch}, self.source, 'fixture')

    def test_model_identity_and_quantization_cannot_change_under_approved_name(self):
        for field, value in [('revision', 'c' * 40), ('quantization', 'different')]:
            template = copy.deepcopy(self.template)
            template['model_configs'][0][field] = value
            with self.assertRaisesRegex(ValueError, 'exact reviewed template'):
                freeze_protocol(template, self.tasks, self.review, self.source, 'fixture')

    def test_unimplemented_baseline_or_gold_split_cannot_start(self):
        template = copy.deepcopy(self.template); template['method_registry']['base']['implemented'] = False
        with self.assertRaises(ValueError): freeze_protocol(template, self.tasks, self.review, self.source, 'fixture')
        with self.assertRaises(ValueError):
            freeze_protocol(self.template, [{**self.tasks[0], 'split': 'test'}], self.review, self.source, 'fixture')


if __name__ == '__main__': unittest.main()
