"""Separate-agent adversarial checks. No model weights or candidate execution.

Run from the package root with its reviewed Python dependencies available.
These probes are independent review material, not part of the source identity.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from scopelock_map.ast_units import assemble_replacements, partition_artifact, PartitionError
from scopelock_map.decoding_methods import parse_schema_payload, patch_schema, GenerationRejected
from scopelock_map.pilot import run_grid, read_records
from scopelock_map.protocol import (digest, file_sha256, freeze_protocol, source_identity,
                                    validate_records, validate_frozen)
from scopelock_map.real_benchmarks import load_generation_tasks, analyze_pilot
from scopelock_map.llr_gate import _align_units, AlignmentUnavailable

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    template = json.loads((ROOT / 'protocols/pilot_template.json').read_text())
    manifest = json.loads((ROOT / 'protocols/public_data_manifest.json').read_text())
    tasks = load_generation_tasks(ROOT / 'data/generation_tasks.jsonl', manifest)
    source = source_identity(ROOT)
    review = {'decision': 'PASS_FOR_GENERATION_PILOT', 'blocking_findings': [],
              'source_sha256': source['source_sha256'], 'template_sha256': digest(template)}
    protocol = freeze_protocol(template, tasks, review, source, '0' * 64)
    return tasks, template, source, review, protocol


class InertEngine:
    def __init__(self): self.calls = 0
    def run_method(self, **kwargs):
        self.calls += 1
        return {'status': 'completed', 'accepted': True, 'edited_source': kwargs['orig_source'],
                'calls': [], 'active_units': [], 'total_units': 1, 'generated_tokens': 0,
                'input_tokens': 0, 'compiler': {'status': 'PASS', 'tool': 'independent_test_double'}}


def make_records(folder):
    tasks, _, _, _, protocol = fixture()
    engine = InertEngine()
    with contextlib.redirect_stdout(io.StringIO()):
        rows = run_grid(engine, tasks, protocol, folder, 'independent-unit-control', evidence_kind='unit_control')
    return tasks, protocol, engine, rows


def replace_record_file(folder, rows):
    Path(folder, 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


class IndependentProbes(unittest.TestCase):
    def test_whitespace_scoring_window_does_not_change_authorized_spans(self):
        part = partition_artifact('x=1\n\ny=2\n', 'python')
        before = [(u.unit_id, u.start_char, u.end_char) for u in part.units]
        mapping = _align_units(part, 1, [(0, 1), (1, 6), (6, 10)])
        first, second = mapping['global:x'][2], mapping['global:y'][2]
        self.assertEqual(first['authorized_source_chars'], [0, 3])
        self.assertEqual(first['scoring_source_chars'], [0, 5])
        self.assertEqual(first['extra_suffix_whitespace'], '\n\n')
        self.assertEqual(second['authorized_source_chars'], [5, 8])
        self.assertEqual(second['scoring_source_chars'], [5, 9])
        self.assertEqual(before, [(u.unit_id, u.start_char, u.end_char) for u in part.units])

    def test_nonwhitespace_and_other_unit_scoring_crossings_rejected(self):
        part = partition_artifact('x=1; y=2\n', 'python')
        with self.assertRaises(AlignmentUnavailable):
            _align_units(part, 1, [(0, 1), (1, 6), (6, 10)])
        with self.assertRaises(AlignmentUnavailable):
            _align_units(part, 1, [(0, 1), (1, 10)])

    def test_scoring_window_cannot_consume_prompt(self):
        part = partition_artifact('x=1\n', 'python')
        with self.assertRaises(AlignmentUnavailable):
            _align_units(part, 1, [(0, 5)])

    def test_gap_swallow_and_ast_escape_attacks(self):
        source = 'def edit():\n    return 1\n\n# protected comment\ndef frozen():\n    return 2\n'
        part = partition_artifact(source, 'python')
        attacks = [
            'def edit():\n    return 3\n"""',
            'def edit():\n    return 3\n@staticmethod',
            'def edit():\n    return 3\n\\',
            'def edit():\n    return 3\ndef injected():\n    return 4',
            'def edit():\n    return 3\nif True:',
        ]
        for attack in attacks:
            with self.subTest(attack=attack), self.assertRaises(PartitionError):
                assemble_replacements(part, {'edit': attack}, authorized_units={'edit'})

    def test_unicode_semicolon_frozen_suffix_exact(self):
        source = 'π = "😀"; later = "é"\r\n# unchanged\r\ndef frozen():\r\n    return later\r\n'
        part = partition_artifact(source, 'python')
        result = assemble_replacements(part, {'global:π': 'π = "界"'}, authorized_units={'global:π'})
        self.assertEqual(result.encode(), source.replace('π = "😀"', 'π = "界"').encode())

    def test_duplicate_escaped_json_keys_and_surrogates_rejected(self):
        schema = patch_schema(['f'])
        for payload in ['{"replacements":{"f":"def f(): pass","\\u0066":"def f(): pass"}}',
                        '{"replacements":{"f":"\\ud800"}}',
                        '{"replacements":{"f":"pass"},"extra":"not authorized"}']:
            with self.subTest(payload=payload), self.assertRaises((GenerationRejected, UnicodeError)):
                parse_schema_payload(payload, schema)

    def test_all_terminal_failures_stay_in_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            _, protocol, _, rows = make_records(folder)
            for index, status in enumerate(['failed', 'abstained', 'timeout', 'invalid', 'interrupted']):
                rows[index]['status'] = status; rows[index]['accepted'] = False
                rows[index]['syntax_valid'] = None
            validate_records(rows, protocol, complete=True)
            live = copy.deepcopy(rows)
            for row in live: row['evidence_kind'] = 'live_model_generation'
            summary = analyze_pilot(live, protocol)
            self.assertEqual(summary['record_count'], 24)
            self.assertIsNone(summary['pass_at_1'])
            self.assertEqual(sum(x['planned_attempts'] for x in summary['methods'].values()), 24)
            self.assertEqual(sum(x['method_accepted_count'] for x in summary['methods'].values()), 19)

    def test_control_records_cannot_be_analyzed_as_live_results(self):
        with tempfile.TemporaryDirectory() as folder:
            _, protocol, _, rows = make_records(folder)
            with self.assertRaises(ValueError): analyze_pilot(rows, protocol)

    def test_raw_source_tamper_cannot_resume_even_when_artifact_hash_recomputed(self):
        with tempfile.TemporaryDirectory() as folder:
            _, protocol, _, rows = make_records(folder)
            artifact = Path(folder, rows[0]['artifact_file'])
            raw = json.loads(artifact.read_text()); raw['original_source'] += '\n# substituted input\n'
            artifact.write_text(json.dumps(raw)); rows[0]['artifact_sha256'] = file_sha256(artifact)
            replace_record_file(folder, rows)
            with self.assertRaises(ValueError): read_records(Path(folder, 'records.jsonl'), protocol)

    def test_summary_token_tamper_cannot_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            _, protocol, _, rows = make_records(folder)
            rows[0]['generated_tokens'] = 100000
            replace_record_file(folder, rows)
            with self.assertRaises(ValueError): read_records(Path(folder, 'records.jsonl'), protocol)

    def test_artifact_outside_directory_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            _, protocol, _, rows = make_records(folder)
            rows[0]['artifact_file'] = '../outside.json'
            replace_record_file(folder, rows)
            with self.assertRaises(ValueError): read_records(Path(folder, 'records.jsonl'), protocol)

    def test_source_guard_blocks_before_model_call(self):
        tasks, _, _, _, protocol = fixture()
        engine = InertEngine()
        def changed_source(): raise ValueError('controlled source drift')
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            run_grid(engine, tasks, protocol, folder, 'independent-unit-control',
                     evidence_kind='unit_control', source_guard=changed_source)
        self.assertEqual(engine.calls, 0)

    def test_lost_failure_trace_counts_are_unknown_not_measured_zero(self):
        tasks, _, _, _, protocol = fixture()
        class LostTraceEngine:
            def run_method(self, **kwargs): raise RuntimeError('controlled lost trace')
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            rows = run_grid(LostTraceEngine(), tasks, protocol, folder, 'independent-unit-control', evidence_kind='unit_control')
        for row in rows:
            self.assertEqual(row['status'], 'failed')
            for key in ('generated_tokens', 'prompt_tokens', 'mask_invocations'):
                self.assertIsNone(row[key], key)

    def test_nonboolean_engine_acceptance_rejected_before_recording(self):
        tasks, _, _, _, protocol = fixture()
        class WrongTypeEngine(InertEngine):
            def run_method(self, **kwargs):
                trace = super().run_method(**kwargs); trace['accepted'] = 'false'; return trace
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            run_grid(WrongTypeEngine(), tasks, protocol, folder, 'independent-unit-control', evidence_kind='unit_control')

    def test_protocol_changes_invalidate_review(self):
        tasks, template, source, review, protocol = fixture()
        for change in [('max_total_new_tokens', 2048), ('max_generations', 2)]:
            mutated = copy.deepcopy(template); mutated['budgets'][change[0]] = change[1]
            with self.assertRaises(ValueError):
                validate_frozen(protocol, mutated, tasks, review, source, '0' * 64)
        mutated = copy.deepcopy(template); mutated['model']['revision'] = 'f' * 40
        with self.assertRaises(ValueError): validate_frozen(protocol, mutated, tasks, review, source, '0' * 64)

    def test_resume_has_no_new_generation_opportunity(self):
        with tempfile.TemporaryDirectory() as folder:
            tasks, protocol, engine, rows = make_records(folder)
            with contextlib.redirect_stdout(io.StringIO()):
                replay = run_grid(engine, tasks, protocol, folder, 'independent-unit-control', evidence_kind='unit_control')
            self.assertEqual(engine.calls, 24); self.assertEqual(replay, rows)


if __name__ == '__main__': unittest.main(verbosity=2)
