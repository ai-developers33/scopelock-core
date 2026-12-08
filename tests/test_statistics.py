import copy
import unittest

from scopelock.experiments.common import digest

from scopelock.experiments.statistics import (analyze_grid, exact_mcnemar, holm_adjust,
                                             paired_permutation, paired_program_bootstrap)


class StatisticalIntegrityTests(unittest.TestCase):
    def test_known_exact_mcnemar_and_holm(self):
        self.assertEqual(exact_mcnemar(0, 0), 1.0)
        self.assertEqual(exact_mcnemar(6, 0), .03125)
        self.assertEqual(holm_adjust([.01, .04, .03]), [.03, .06, .06])

    def test_repeated_views_do_not_create_independent_programs(self):
        result = paired_program_bootstrap([1] * 50 + [0] * 50, ['a'] * 50 + ['b'] * 50)
        self.assertEqual(result['independent_programs'], 2)
        self.assertEqual(result['estimate'], .5)
        self.assertIsNone(result['ci95'])
        self.assertEqual(paired_permutation([1] * 50, ['a'] * 50)['p_value'], 1)

    def test_constant_program_effect_bootstrap(self):
        result = paired_program_bootstrap([1] * 10, list(range(10)), draws=100)
        self.assertEqual(result['ci95'], [1, 1])

    def test_complete_grid_and_all_failure_denominators(self):
        protocol = {'frozen': True, 'tasks': [
            {'task_id': 't', 'dataset': 'fixture', 'group_id': 'g'}],
            'methods': ['base', 'new'], 'models': ['m'], 'seeds': [1],
            'model_configs': [{'name': 'm', 'revision': 'model-fixture', 'tokenizer_revision': 'tokenizer-fixture'}],
            'source': {'source_sha256': 'source-fixture'},
            'baseline': 'base', 'primary_metric': 'target_pass'}
        protocol['protocol_sha256'] = digest(protocol)
        rows = [{'task_id': 't', 'dataset': 'fixture', 'group_id': 'g', 'model': 'm', 'method': m,
                 'seed': 1, 'protocol_sha256': protocol['protocol_sha256'], 'evidence_kind': 'live_model_inference',
                 'source_sha256': 'source-fixture', 'revision': 'model-fixture', 'tokenizer_revision': 'tokenizer-fixture',
                 'status': 'abstained' if m == 'new' else 'completed',
                 'oracle': {'target_pass': m == 'base'}} for m in ['base', 'new']]
        result = analyze_grid(rows, protocol)['comparisons'][0]
        self.assertEqual((result['attempts'], result['method_passes'], result['baseline_passes']), (1, 0, 1))
        self.assertEqual(result['abstentions'], 1)
        tested = copy.deepcopy(rows)
        tested[1].update(status='completed', certification_status='VERIFIED_TESTED')
        result = analyze_grid(tested, protocol)['comparisons'][0]
        self.assertEqual(result['certified_edits'], 0)
        self.assertEqual(result['tested_edits'], 1)
        self.assertEqual(result['accepted_verified_edits'], 1)
        self.assertIsNone(result['success_conditional_on_certified'])
        for bad in [rows[:1], rows + rows[:1]]:
            with self.assertRaises(ValueError): analyze_grid(bad, protocol)
        bad = copy.deepcopy(rows); bad[0]['evidence_kind'] = 'simulated'
        with self.assertRaises(ValueError): analyze_grid(bad, protocol)
        bad = copy.deepcopy(rows); bad[0]['protocol_sha256'] = 'different'
        with self.assertRaises(ValueError): analyze_grid(bad, protocol)


if __name__ == '__main__':
    unittest.main()
