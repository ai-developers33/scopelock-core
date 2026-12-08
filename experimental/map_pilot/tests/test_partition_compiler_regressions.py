"""Boundary attacks and fail-closed static compiler evidence for the MAP pilot."""
import dataclasses
import importlib.util
import json
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scopelock_map.ast_units import PartitionError, assemble_replacements, partition_artifact
from scopelock_map.compiler_oracle import (CompilerDiagnostic, CompilerResult, introduced_diagnostics,
    run_pyright_diagnostics, run_sql_diagnostics, find_newly_broken_frozen_units)


class PartitionBoundaryTests(unittest.TestCase):
    def test_semicolon_and_unicode_spans_are_disjoint_and_exact(self):
        source = 'π = "é😀"; second = 2\n\ndef café(x):\n    return x + 1\n'
        part = partition_artifact(source, 'python')
        self.assertEqual(part.status, 'PASS', part.reasons)
        self.assertEqual([u.unit_id for u in part.units], ['global:π', 'global:second', 'café'])
        self.assertEqual([u.source_text for u in part.units[:2]], ['π = "é😀"', 'second = 2'])
        self.assertTrue(all(a.end_char <= b.start_char for a,b in zip(part.units,part.units[1:])))
        self.assertEqual(assemble_replacements(part, {}).encode(), source.encode())
        edited = assemble_replacements(part, {'global:π': 'π = "new"'}, authorized_units={'global:π'})
        self.assertEqual(edited, 'π = "new"; second = 2\n\ndef café(x):\n    return x + 1\n')
        for unit in part.units:
            self.assertEqual(source.encode()[unit.start_byte:unit.end_byte].decode(), unit.source_text)

    def test_ambiguous_same_line_diagnostic_needs_column(self):
        part = partition_artifact('a = 1; b = 2\n', 'python')
        self.assertIsNone(part.unit_covering_line(1))
        self.assertEqual(part.unit_covering_position(1, 8), 'global:b')

    def test_class_method_edit_preserves_context_and_crlf_bytes(self):
        source = '# é\r\nclass C:\r\n    label = "原"\r\n    def first(self):\r\n        return 1\r\n\r\n    def second(self):\r\n        return 2\r\n'
        part = partition_artifact(source, 'python')
        self.assertEqual(part.status, 'PASS')
        self.assertEqual(assemble_replacements(part, {}), source)
        edited = assemble_replacements(part, {'C.first': '    def first(self):\r\n        return 10'})
        self.assertEqual(edited, source.replace('return 1\r\n', 'return 10\r\n'))
        self.assertEqual(part.class_insert_offsets, {})

    def test_multiline_and_decorated_header_tokenization(self):
        source = '@decorate("x:y")\ndef f(\n    x: tuple[str, str] = ("a:b", "c"),\n):\n    return x\n'
        part = partition_artifact(source, 'python')
        self.assertEqual(part.status, 'PASS', part.reasons)
        unit = part.unit_by_id['f']
        self.assertTrue(unit.source_text[:unit.header_end_rel].endswith('):'))
        self.assertEqual(assemble_replacements(part, {}), source)

    def test_decorator_cannot_attach_to_protected_function(self):
        source = 'def f():\n    return 1\n\ndef g():\n    return 2\n'
        part = partition_artifact(source, 'python')
        with self.assertRaises(PartitionError):
            assemble_replacements(part, {'f': 'def f():\n    return 1\n\n@evil'})

    def test_no_sibling_insert_rename_import_or_class_escape(self):
        source = 'class C:\n    def first(self):\n        return 1\n\n    def second(self):\n        return 2\n'
        part = partition_artifact(source, 'python')
        attacks = [
            '    def renamed(self):\n        return 3',
            '    def first(self):\n        return 3\n    def inserted(self):\n        return 4',
            '    def first(self):\n        return 3\n\ndef escaped():\n    return 4',
            '    def first(self):\n        return 3\n\nimport os',
        ]
        for replacement in attacks:
            with self.subTest(replacement=replacement), self.assertRaises(PartitionError):
                assemble_replacements(part, {'C.first': replacement})

    def test_semicolon_sibling_insert_and_assignment_rename_rejected(self):
        part = partition_artifact('a = 1; b = 2\n', 'python')
        for replacement in ('a = 3; hidden = 4', 'renamed = 3', 'a = b = 3'):
            with self.subTest(replacement=replacement), self.assertRaises(PartitionError):
                assemble_replacements(part, {'global:a': replacement})

    def test_statement_cannot_change_protected_module_context(self):
        part = partition_artifact('a = 1\ndef f():\n    return a\n', 'python')
        with self.assertRaises(PartitionError):
            assemble_replacements(part, {'global:a': '"new module docstring"\na = 2'})

    def test_forged_intervals_and_unknown_permissions_rejected(self):
        part = partition_artifact('a = 1; b = 2\n', 'python')
        with self.assertRaises(PartitionError): assemble_replacements(part, {'global:a': 'a = 3'}, authorized_units={'global:b'})
        with self.assertRaises(PartitionError): assemble_replacements(part, {'unknown': 'x = 1'})
        changed = dataclasses.replace(part.units[0], end_char=part.units[1].end_char)
        part.units[0] = changed; part.unit_by_id[changed.unit_id] = changed
        with self.assertRaises(PartitionError): assemble_replacements(part, {})

    def test_duplicate_names_have_stable_distinct_ids(self):
        source = 'def f():\n    return 1\ndef f():\n    return 2\n'
        part = partition_artifact(source, 'python')
        self.assertEqual([u.unit_id for u in part.units], ['f','f#1'])
        edited = assemble_replacements(part, {'f': 'def f():\n    x = 3\n    return x'})
        after = partition_artifact(edited, 'python')
        self.assertEqual([u.unit_id for u in after.units], ['f','f#1'])
        self.assertEqual(after.unit_by_id['f#1'].source_text, part.unit_by_id['f#1'].source_text)

    def test_unsupported_sql_and_indentation_abstain(self):
        sql = partition_artifact("WITH t AS (SELECT 'a) AS (' AS x) SELECT * FROM t", 'sql')
        self.assertEqual(sql.status, 'UNKNOWN')
        with self.assertRaises(PartitionError): assemble_replacements(sql, {})
        tabs = partition_artifact('class C:\n\tdef f(self):\n\t\treturn 1\n', 'python')
        self.assertEqual(tabs.status, 'UNKNOWN')
        self.assertEqual(partition_artifact('def bad(:\n', 'python').status, 'VIOLATED')


def diagnostic(message='full message\n  multiline detail', rule='reportUndefinedVariable', line=1, column=1, severity='error'):
    return {'file': None, 'severity': severity, 'message': message, 'rule': rule,
            'range': {'start': {'line': line-1, 'character': column-1}, 'end': {'line': line-1, 'character': column+1}}}


def fake_process(entries=None, returncode=None, summary_override=None):
    entries = entries or []
    def run(command, **kwargs):
        copied = json.loads(json.dumps(entries))
        for item in copied: item['file'] = str(Path(command[-1]).parent/'candidate.py')
        errors = sum(item['severity']=='error' for item in copied)
        summary = {'filesAnalyzed':1,'errorCount':errors,'warningCount':sum(item['severity']=='warning' for item in copied)}
        summary.update(summary_override or {})
        payload = {'version':'test-fixture','generalDiagnostics':copied,'summary':summary}
        return subprocess.CompletedProcess(command, (1 if errors else 0) if returncode is None else returncode,
                                           stdout=json.dumps(payload), stderr='')
    return run


class CompilerEvidenceTests(unittest.TestCase):
    def check_mock(self, entries=None, **kwargs):
        with patch('scopelock_map.compiler_oracle.shutil.which', return_value='/mock/pyright'), \
             patch('scopelock_map.compiler_oracle.subprocess.run', side_effect=fake_process(entries, **kwargs)):
            return run_pyright_diagnostics('x = 1\n')

    def test_unavailable_checker_is_unknown_not_success(self):
        with patch('scopelock_map.compiler_oracle.shutil.which', return_value=None), \
             patch('scopelock_map.compiler_oracle.importlib.util.find_spec', return_value=None):
            result = run_pyright_diagnostics('x = 1\n')
        self.assertEqual(result.status, 'UNKNOWN')
        self.assertTrue(result.errors)

    def test_tool_timeout_and_malformed_output_are_unknown(self):
        for response in (subprocess.TimeoutExpired('pyright', 1),
                         subprocess.CompletedProcess([],0,stdout='not-json',stderr='broken')):
            with self.subTest(response=response), patch('scopelock_map.compiler_oracle.shutil.which', return_value='/mock/pyright'):
                with patch('scopelock_map.compiler_oracle.subprocess.run', side_effect=response if isinstance(response,Exception) else None,
                           return_value=response):
                    self.assertEqual(run_pyright_diagnostics('x = 1\n').status,'UNKNOWN')
        self.assertEqual(self.check_mock(returncode=2).status,'UNKNOWN')
        self.assertEqual(self.check_mock(summary_override={'filesAnalyzed':0}).status,'UNKNOWN')
        self.assertEqual(self.check_mock([diagnostic()], summary_override={'errorCount':0}).status,'UNKNOWN')

    def test_missing_dependency_is_unknown_with_full_diagnostic(self):
        result = self.check_mock([diagnostic(rule='reportMissingImports')])
        self.assertEqual(result.status,'UNKNOWN')
        self.assertEqual(result.diagnostics[0].message,'full message\n  multiline detail')

    def test_diagnostic_multiplicity_and_multiline_details_preserved(self):
        result = self.check_mock([diagnostic(),diagnostic(),diagnostic('warning detail', severity='warning')])
        self.assertEqual(result.status,'VIOLATED')
        self.assertEqual(len(result.diagnostics),3)
        self.assertEqual(result.diagnostics[0].message,'full message\n  multiline detail')
        self.assertEqual(result.diagnostics[0].source_file,'candidate.py')
        self.assertEqual(result.to_dict()['diagnostics'][1]['end_column_1idx'],3)
        baseline = CompilerResult('VIOLATED',result.diagnostics[:1],1,'pyright')
        self.assertEqual(len(introduced_diagnostics(baseline,result)),2)

    def test_pass_is_explicit_and_warnings_are_retained(self):
        self.assertEqual(self.check_mock().status,'PASS')
        warning = self.check_mock([diagnostic('visible warning',severity='warning')])
        self.assertEqual(warning.status,'PASS')
        self.assertEqual(len(warning.diagnostics),1)

    def test_syntax_failure_and_suppression_controls_are_explicit(self):
        self.assertEqual(run_pyright_diagnostics('def broken(:').status,'VIOLATED')
        self.assertEqual(run_pyright_diagnostics('# pyright: ignore\nx = absent\n').status,'UNKNOWN')
        self.assertEqual(run_pyright_diagnostics('x = absent # type: ignore\n').status,'UNKNOWN')
        self.assertEqual(run_pyright_diagnostics('x=1', float('inf')).status,'UNKNOWN')

    def test_static_analysis_never_executes_module_body(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder)/'must-not-exist'
            source = 'from pathlib import Path\nPath('+repr(str(marker))+').write_text("executed")\n'
            with patch('scopelock_map.compiler_oracle.shutil.which', return_value='/mock/pyright'), \
                 patch('scopelock_map.compiler_oracle.subprocess.run', side_effect=fake_process()):
                self.assertEqual(run_pyright_diagnostics(source).status,'PASS')
            self.assertFalse(marker.exists())

    def test_delta_cannot_cancel_new_error_in_different_unit(self):
        original = partition_artifact('def f():\n    return absent\n\ndef g():\n    return 1\n','python')
        edited = partition_artifact('def f():\n    return 1\n\ndef g():\n    return absent\n','python')
        before = CompilerResult('VIOLATED',[CompilerDiagnostic('pyright',2,'undefined','same',column_1idx=12)],1,'pyright')
        after = CompilerResult('VIOLATED',[CompilerDiagnostic('pyright',5,'undefined','same',column_1idx=12)],1,'pyright')
        self.assertEqual(len(introduced_diagnostics(before,after,original,edited)),1)
        with self.assertRaises(ValueError): introduced_diagnostics(CompilerResult('UNKNOWN',[],1,'pyright'),after)

    def test_frozen_diagnostic_attribution_does_not_grant_permission(self):
        source = 'def f():\n    return 1\n\ndef g():\n    return absent\n'
        part = partition_artifact(source,'python')
        checked = CompilerResult('VIOLATED',[CompilerDiagnostic('pyright',5,'undefined','same',column_1idx=12)],1,'pyright')
        with patch('scopelock_map.compiler_oracle.run_pyright_diagnostics', return_value=checked):
            result = find_newly_broken_frozen_units(part,source,{'f'},CompilerResult('PASS',[],1,'pyright'))
        self.assertEqual(result.status,'VIOLATED')
        self.assertEqual(result.affected_frozen_units,['g'])
        self.assertEqual(result.scope_necessity,'candidate_specific_not_permission_authority')

    def test_sql_without_schema_never_passes(self):
        result = run_sql_diagnostics('SELECT missing FROM orders')
        self.assertEqual(result.status,'UNKNOWN')
        self.assertTrue(result.errors)

    @unittest.skipUnless(importlib.util.find_spec('sqlglot'), 'Optional SQL static parser unavailable')
    def test_sql_explain_checks_schema_without_invoking_query_function(self):
        calls=[]
        def schema():
            connection=sqlite3.connect(':memory:')
            connection.execute('CREATE TABLE t (amount INTEGER)')
            connection.create_function('trap',0,lambda: calls.append('executed'))
            return connection
        self.assertEqual(run_sql_diagnostics('SELECT trap() FROM t',sqlite_conn_factory=schema).status,'PASS')
        self.assertEqual(calls,[])
        self.assertEqual(run_sql_diagnostics('SELECT missing FROM t',sqlite_conn_factory=schema).status,'VIOLATED')
        self.assertEqual(run_sql_diagnostics('SELECT extension_func() FROM t',sqlite_conn_factory=schema).status,'UNKNOWN')
        self.assertEqual(run_sql_diagnostics('DELETE FROM t',sqlite_conn_factory=schema).status,'UNKNOWN')


if __name__=='__main__': unittest.main()
