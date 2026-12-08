"""Regressions for failure modes uncovered while building the live experiment."""
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from scopelock.automaton import EditableHole, PushdownBoundaryAutomaton, assemble_spliced_artifact, compile_splice_plan
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.pdg import extract_pdg
from scopelock.experiments.analyze import analyze, cluster_interval
from scopelock.experiments.common import ModelTask
from scopelock.experiments.editing import apply_unified_diff, edit_task
from scopelock.experiments.live import oracle_preflight, select_tasks
from scopelock.experiments.sandbox import evaluate_isolated, oracle_runtime


class StructuralRegressions(unittest.TestCase):
    source = 'def alpha(x):\n    return x\n\ndef beta(x):\n    return alpha(x)\n\ndef gamma(x):\n    return beta(x)\n'

    def test_multihop_static_closure_without_probes(self):
        result = compute_signature_adaptive_closure('Rename the parameter of alpha and update callers.', extract_pdg(self.source, 'python'))
        self.assertEqual(result.closed_region, {'alpha', 'beta', 'gamma'})

    def test_probe_only_expansion_stops_at_unchanged_interface(self):
        graph = extract_pdg(self.source, 'python')
        result = compute_signature_adaptive_closure('Optimize alpha.', graph, draft_probes={'alpha': 'changed'})
        self.assertEqual(result.closed_region, {'alpha', 'beta'})

    def test_keyword_only_and_variadic_interfaces_are_distinguished(self):
        forms = ['def fn(x): pass', 'def fn(x, /): pass', 'def fn(x, *, y): pass',
                 'def fn(x, *, y=1): pass', 'def fn(x, *args): pass', 'def fn(x, **kwargs): pass']
        signatures = [extract_pdg(s, 'python').units['fn'].signature_repr for s in forms]
        self.assertEqual(len(set(signatures)), len(forms))

    def test_duplicate_units_rejected(self):
        with self.assertRaises(ValueError):
            extract_pdg('def fn(): pass\ndef fn(): pass\n', 'python')

    def test_unknown_and_overlapping_regions_rejected(self):
        graph = extract_pdg(self.source, 'python')
        with self.assertRaises(ValueError):
            compile_splice_plan(graph, {'missing'})
        graph.units['beta'] = replace(graph.units['beta'], start_char=0)
        with self.assertRaises(ValueError):
            compile_splice_plan(graph, {'alpha', 'beta'})

    def test_python_string_anchor_and_valid_spillover(self):
        graph = extract_pdg(self.source, 'python')
        plan = compile_splice_plan(graph, {'alpha'})
        candidate = 'def alpha(x):\n    return """text\ndef beta(x):\n    fake\n"""\n\ndef injected():\n    return 9\n'
        edited, valid = assemble_spliced_artifact(plan, {0: candidate})
        self.assertTrue(valid[0])
        self.assertIn('def beta(x):\n    fake', edited)
        self.assertNotIn('def injected', edited)
        self.assertTrue(edited.endswith(self.source[self.source.index('\ndef beta'):]))

    def test_sql_comment_and_quote_delimiters(self):
        hole = EditableHole(0, ('cte',), 'sql', 'cte AS (SELECT 1)', '')
        candidate = "cte AS (SELECT 'it''s )' AS val /* ) */ -- )\n) junk"
        bounded, valid = PushdownBoundaryAutomaton('sql').sanitize_and_bound_hole(candidate, hole)
        self.assertTrue(valid)
        self.assertEqual(bounded, candidate[:-5])

    def test_iac_comment_and_string_delimiters(self):
        hole = EditableHole(0, ('terraform_data.sample',), 'iac', 'resource "terraform_data" "sample" {}', '')
        candidate = 'resource "terraform_data" "sample" {\n input = "}" # }\n} garbage'
        bounded, valid = PushdownBoundaryAutomaton('iac').sanitize_and_bound_hole(candidate, hole)
        self.assertTrue(valid)
        self.assertEqual(bounded, candidate[:-8])

    def test_malformed_python_is_visible_and_frozen_bytes_survive(self):
        graph = extract_pdg(self.source, 'python')
        plan = compile_splice_plan(graph, {'alpha'})
        edited, valid = assemble_spliced_artifact(plan, {0: 'def alpha(:\n'})
        self.assertFalse(valid[0])
        self.assertTrue(edited.endswith(plan.frozen_spans[-1].verbatim_text))


class HarnessRegressions(unittest.TestCase):
    def test_patch_rejects_wrong_context_and_wrong_counts(self):
        source = 'one\ntwo\nthree\n'
        good = '--- before\n+++ after\n@@ -2 +2 @@\n-two\n+TWO\n'
        self.assertEqual(apply_unified_diff(source, good), 'one\nTWO\nthree\n')
        for broken in [good.replace('-two', '-wrong'), good.replace('-2 +2', '-2,2 +2')]:
            with self.assertRaises(ValueError):
                apply_unified_diff(source, broken)

    def test_patch_insertion_deletion_and_no_final_newline(self):
        self.assertEqual(apply_unified_diff('a\nb\n', '--- a\n+++ b\n@@ -1,0 +2 @@\n+x\n'), 'a\nx\nb\n')
        self.assertEqual(apply_unified_diff('a\nb\n', '--- a\n+++ b\n@@ -2 +1,0 @@\n-b\n'), 'a\n')
        self.assertEqual(apply_unified_diff('a\n', '--- a\n+++ b\n@@ -1 +1 @@\n-a\n+b\n\\ No newline at end of file\n'), 'b')

    def test_model_task_cannot_include_gold_or_tests(self):
        task = ModelTask.from_record({'task_id': 't', 'domain': 'python', 'original_source': 'x=1',
                                      'instruction': 'edit', 'gold_source': 'SECRET', 'tests': 'SECRET'})
        self.assertNotIn('SECRET', repr(task))
        self.assertFalse(hasattr(task, 'gold_source'))

    def test_pilot_is_balanced_and_repeatable(self):
        tasks = [{'task_id': str(i) + domain + kind, 'domain': domain, 'edit_type': kind}
                 for domain in ['python', 'sql', 'iac'] for kind in ['local', 'interface'] for i in range(20)]
        selected = select_tasks(tasks, 24, 123)
        self.assertEqual(selected, select_tasks(tasks[::-1], 24, 123))
        self.assertEqual(set(Counter((t['domain'], t['edit_type']) for t in selected).values()), {4})

    def test_no_closure_ablation_keeps_header_probe(self):
        class Backend:
            def __init__(self): self.purposes = []
            def count_tokens(self, text): return len(text.split())
            def generate(self, prompt, cap, purpose, **kwargs):
                self.purposes.append(purpose)
                return 'def alpha(x):' if purpose.startswith('probe:') else 'def alpha(x):\n    return x + 1\n'
        backend = Backend()
        task = ModelTask('unit', 'python', StructuralRegressions.source, 'Optimize alpha.')
        config = {'min_full_tokens': 128, 'max_total_new_tokens': 1024, 'probe_tokens': 64, 'max_hole_tokens': 256}
        result = edit_task(task, 'ScopeLock-NoSigClosure', backend, config)
        self.assertEqual(backend.purposes, ['probe:alpha', 'hole:alpha'])
        self.assertEqual(result['selected_units'], ['alpha'])

    def test_few_groups_do_not_get_pseudoreplicated_intervals(self):
        interval = cluster_interval([1] * 50 + [0] * 50, ['one'] * 50 + ['two'] * 50)
        self.assertEqual(interval['mean'], .5)
        self.assertEqual(interval['groups'], 2)
        self.assertIsNone(interval['ci95'])

    def test_incomplete_live_results_cannot_produce_final_table(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'manifest.json').write_text(json.dumps({'run_hash': 'test-only', 'identity': {
                'task_ids': ['a'], 'config': {'methods': ['ScopeLock'], 'seeds': [1]}}}))
            (root / 'records.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                analyze(root)
            self.assertFalse((root / 'analysis.json').exists())

    def test_isolated_executor_network_denied(self):
        self.assertTrue(oracle_preflight()['joint_success'])

    def test_separate_oracle_interpreter_preserves_venv_and_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            venv = Path(td) / 'oracle'
            subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(venv)], check=True)
            python = str(venv / 'bin/python')
            self.assertEqual(oracle_runtime(python)['prefix'], str(venv))
            candidate = ('import sys, socket\n'
                         f'assert sys.prefix == {str(venv)!r}\n'
                         'try:\n    socket.socket()\nexcept PermissionError:\n    pass\n'
                         'else:\n    raise AssertionError("network access not denied")\n')
            result = evaluate_isolated({'fixture': {'kind': 'probe'}, 'candidate': candidate},
                                       python_executable=python)
            self.assertTrue(result['joint_success'], result)


if __name__ == '__main__':
    unittest.main()
