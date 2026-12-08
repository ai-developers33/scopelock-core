"""Static compiler evidence with explicit PASS, VIOLATED and UNKNOWN outcomes.

Candidate Python is parsed/compiled, never imported or executed. Pyright tool
failures and unresolved dependencies are UNKNOWN. SQL uses parsing and read-only
EXPLAIN compilation only when an explicit SQLite schema is supplied. Diagnostics
are evidence about a candidate, never proof that broader edit scope is necessary.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import math
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import tokenize
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import quote

from .ast_units import PartitionedArtifact, partition_artifact


@dataclass(frozen=True)
class CompilerDiagnostic:
    tool: str
    line_1idx: int
    rule: str
    message: str
    severity: str = 'error'
    column_1idx: Optional[int] = None
    end_line_1idx: Optional[int] = None
    end_column_1idx: Optional[int] = None
    source_file: str = 'candidate.py'

    def signature_key(self):
        """Location-invariant multiset key; message text is never truncated."""
        return self.tool, self.source_file, self.severity, self.rule, self.message

    def to_dict(self): return asdict(self)


@dataclass
class CompilerResult:
    status: str
    diagnostics: list[CompilerDiagnostic]
    elapsed_ms: float
    tool: str
    assumptions: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in {'PASS', 'VIOLATED', 'UNKNOWN'}: raise ValueError('Invalid compiler status')

    def to_dict(self): return asdict(self)


@dataclass
class DiagnosticDelta:
    status: str
    diagnostics: list[CompilerDiagnostic]
    introduced_diagnostics: list[CompilerDiagnostic]
    affected_frozen_units: list[str]
    elapsed_ms: float
    errors: list[str] = field(default_factory=list)
    scope_necessity: str = 'candidate_specific_not_permission_authority'

    def to_dict(self): return asdict(self)


def _result(started, status, tool, diagnostics=None, errors=None, metadata=None, assumptions=None):
    return CompilerResult(status, diagnostics or [], (time.perf_counter()-started)*1000, tool,
                          assumptions or [], errors or [], metadata or {})


def _suppression_directives(source):
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(source).readline)
                if t.type == tokenize.COMMENT and re.match(r'#\s*(?:pyright\s*:|type\s*:\s*ignore\b)', t.string, re.I)]
    except (tokenize.TokenError, IndentationError):
        return []  # The independent compiler syntax check handles these cases.


def run_pyright_diagnostics(python_source: str, timeout_sec: float = 8.0) -> CompilerResult:
    started = time.perf_counter()
    assumptions = ['Python syntax and Pyright basic-mode static diagnostics only; no behavioral proof.',
                   'Candidate source is never imported or executed. Inline checker controls are unsupported.',
                   'Missing imports/module sources, incomplete checker results and tool failures return UNKNOWN.']
    if not isinstance(python_source, str):
        return _result(started, 'UNKNOWN', 'python_compile', errors=['Source is not text'], assumptions=assumptions)
    if type(timeout_sec) not in (int, float) or not math.isfinite(timeout_sec) or timeout_sec <= 0:
        return _result(started, 'UNKNOWN', 'pyright', errors=['Timeout must be positive'], assumptions=assumptions)
    try:
        ast.parse(python_source)
        compile(python_source, '<candidate.py>', 'exec')
    except (SyntaxError, ValueError) as exc:
        diagnostic = CompilerDiagnostic('python_compile', int(getattr(exc, 'lineno', None) or 1),
                                          type(exc).__name__, str(getattr(exc, 'msg', exc)),
                                          column_1idx=getattr(exc, 'offset', None))
        return _result(started, 'VIOLATED', 'python_compile', [diagnostic], assumptions=assumptions)
    except (RecursionError, MemoryError, UnicodeError) as exc:
        return _result(started, 'UNKNOWN', 'python_compile', errors=[type(exc).__name__], assumptions=assumptions)
    suppressed = _suppression_directives(python_source)
    if suppressed:
        return _result(started, 'UNKNOWN', 'pyright', errors=['Source contains unsupported type-checker control directives'],
                       metadata={'directives': suppressed}, assumptions=assumptions)
    binary = shutil.which('pyright')
    if binary:
        command = [binary]
    else:
        try:
            available = importlib.util.find_spec('pyright') is not None
        except (ImportError, ValueError):
            available = False
        if not available:
            return _result(started, 'UNKNOWN', 'pyright', errors=['Pyright is unavailable; syntax success is not type-check success'], assumptions=assumptions)
        command = [sys.executable, '-m', 'pyright']
    try:
        with tempfile.TemporaryDirectory(prefix='scopelock-static-') as folder:
            path = Path(folder)
            (path/'candidate.py').write_text(python_source, encoding='utf-8', newline='')
            configuration = {'include': ['candidate.py'], 'typeCheckingMode': 'basic',
                             'pythonVersion': f'{sys.version_info.major}.{sys.version_info.minor}',
                             'reportMissingImports': 'error', 'reportMissingModuleSource': 'error',
                             'reportMissingTypeStubs': 'none'}
            (path/'pyrightconfig.json').write_text(json.dumps(configuration), encoding='utf-8')
            proc = subprocess.run(command + ['--outputjson', '--project', str(path/'pyrightconfig.json')],
                                  cwd=folder, capture_output=True, text=True, timeout=timeout_sec)
            if proc.returncode not in (0, 1):
                return _result(started, 'UNKNOWN', 'pyright', errors=['Pyright failed with exit code ' + str(proc.returncode)],
                    metadata={'stdout': proc.stdout, 'stderr': proc.stderr}, assumptions=assumptions)
            try:
                payload = json.loads(proc.stdout)
                entries = payload['generalDiagnostics']
                summary = payload['summary']
                if not isinstance(entries, list) or not isinstance(summary, dict) or summary.get('filesAnalyzed', 0) < 1:
                    raise ValueError('No complete candidate analysis was reported')
                diagnostics = []
                for item in entries:
                    if not isinstance(item, dict) or not isinstance(item.get('message'), str) or not isinstance(item.get('file'), str) or item.get('severity') not in {'error', 'warning', 'information'}:
                        raise ValueError('Malformed diagnostic')
                    location, ending = item['range']['start'], item['range']['end']
                    if any(type(p.get(k)) is not int or p[k] < 0 for p in (location, ending) for k in ('line', 'character')):
                        raise ValueError('Malformed diagnostic position')
                    source_file = 'candidate.py' if Path(item['file']).resolve() == (path/'candidate.py').resolve() else item['file']
                    diagnostics.append(CompilerDiagnostic('pyright', location['line']+1,
                        str(item.get('rule', 'pyright_error')), item['message'], item['severity'],
                        location['character']+1, ending['line']+1, ending['character']+1, source_file))
                error_count = sum(d.severity == 'error' for d in diagnostics)
                if summary.get('errorCount') != error_count or (proc.returncode == 0 and error_count) or (proc.returncode == 1 and not error_count):
                    raise ValueError('Checker exit code/summary contradict diagnostic contents')
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                return _result(started, 'UNKNOWN', 'pyright', errors=['Malformed or incomplete Pyright output: ' + str(exc)],
                    metadata={'stdout': proc.stdout, 'stderr': proc.stderr}, assumptions=assumptions)
            missing_rules = {'reportMissingImports', 'reportMissingModuleSource', 'reportMissingTypeStubs'}
            missing = [d for d in diagnostics if d.rule in missing_rules]
            outside = any(d.source_file != 'candidate.py' for d in diagnostics)
            status = 'UNKNOWN' if missing or outside else 'VIOLATED' if error_count else 'PASS'
            return _result(started, status, 'pyright', diagnostics,
                errors=['Unresolved imports/dependency context or diagnostics outside the supplied artifact'] if missing or outside else [],
                metadata={'version': payload.get('version'), 'summary': summary, 'stderr': proc.stderr,
                          'configuration': configuration, 'column_encoding': 'pyright_utf16_code_units'}, assumptions=assumptions)
    except subprocess.TimeoutExpired:
        return _result(started, 'UNKNOWN', 'pyright', errors=['Pyright timeout'], assumptions=assumptions)
    except (OSError, UnicodeError) as exc:
        return _result(started, 'UNKNOWN', 'pyright', errors=['Pyright invocation failed: ' + type(exc).__name__ + ': ' + str(exc)], assumptions=assumptions)


analyze_python = run_pyright_diagnostics


def run_sql_diagnostics(sql_source: str, sqlite_db_path: Optional[str] = None,
                        sqlite_conn_factory: Optional[Callable[[], sqlite3.Connection]] = None) -> CompilerResult:
    started = time.perf_counter()
    assumptions = ['SQLite query parsing and EXPLAIN QUERY PLAN preparation only; candidate query is not executed.',
                   'An explicit database schema is required; no schema means UNKNOWN.',
                   'SQL partition/assembly remains unsupported independently of this static checker.']
    try:
        import sqlglot
        from sqlglot import expressions as exp
        expressions = sqlglot.parse(sql_source, read='sqlite')
    except ImportError:
        return _result(started, 'UNKNOWN', 'sqlglot', errors=['SQL parser unavailable'], assumptions=assumptions)
    except Exception as exc:
        if type(exc).__name__ in {'ParseError', 'TokenError'}:
            return _result(started, 'VIOLATED', 'sqlglot', [CompilerDiagnostic('sqlglot', 1, 'SQLParseError', str(exc))], assumptions=assumptions)
        return _result(started, 'UNKNOWN', 'sqlglot', errors=['Parser failure: ' + type(exc).__name__ + ': ' + str(exc)], assumptions=assumptions)
    if len(expressions) != 1 or not isinstance(expressions[0], exp.Query):
        return _result(started, 'UNKNOWN', 'sqlglot', errors=['Only one read-only SQL query is supported'], assumptions=assumptions)
    if not sqlite_db_path and sqlite_conn_factory is None:
        return _result(started, 'UNKNOWN', 'sqlite3', errors=['No schema/database supplied'], assumptions=assumptions)
    if sqlite_db_path and sqlite_conn_factory is not None:
        return _result(started, 'UNKNOWN', 'sqlite3', errors=['Supply one schema source, not two'], assumptions=assumptions)
    connection = None
    try:
        if sqlite_db_path:
            path = Path(sqlite_db_path).resolve()
            if not path.is_file():
                return _result(started, 'UNKNOWN', 'sqlite3', errors=['Schema database is unavailable'], assumptions=assumptions)
            connection = sqlite3.connect('file:' + quote(str(path), safe='/') + '?mode=ro', uri=True)
        else:
            connection = sqlite_conn_factory()
        if not isinstance(connection, sqlite3.Connection):
            return _result(started, 'UNKNOWN', 'sqlite3', errors=['Schema factory did not return a SQLite connection'], assumptions=assumptions)
        # Deny all write/attach/pragma capabilities during preparation. EXPLAIN
        # prepares the query but does not invoke its row-producing operations.
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        def authorize(action, arg1, arg2, database, trigger):
            if action not in allowed: return sqlite3.SQLITE_DENY
            if action == sqlite3.SQLITE_FUNCTION and str(arg2 or arg1).lower() == 'load_extension': return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        connection.set_authorizer(authorize)
        connection.execute('EXPLAIN QUERY PLAN ' + sql_source).fetchall()
        return _result(started, 'PASS', 'sqlite3', assumptions=assumptions)
    except sqlite3.OperationalError as exc:
        message = str(exc)
        if any(part in message.lower() for part in ('no such table:', 'no such column:', 'ambiguous column name:', 'syntax error', 'misuse of aggregate', 'circular reference:')):
            return _result(started, 'VIOLATED', 'sqlite3', [CompilerDiagnostic('sqlite3', 1, 'SQLSchemaError', message)], assumptions=assumptions)
        return _result(started, 'UNKNOWN', 'sqlite3', errors=['Unresolved SQL dependency or checker failure: ' + message], assumptions=assumptions)
    except Exception as exc:
        return _result(started, 'UNKNOWN', 'sqlite3', errors=['Schema/checker failure: ' + type(exc).__name__ + ': ' + str(exc)], assumptions=assumptions)
    finally:
        if isinstance(connection, sqlite3.Connection): connection.close()


def _character_column(source, diagnostic, metadata):
    if diagnostic.column_1idx is None: return None
    if metadata.get('column_encoding') != 'pyright_utf16_code_units': return diagnostic.column_1idx
    lines = source.splitlines(keepends=True)
    if not 1 <= diagnostic.line_1idx <= len(lines): return None
    byte_count = (diagnostic.column_1idx-1)*2
    try:
        prefix = lines[diagnostic.line_1idx-1].encode('utf-16-le')[:byte_count].decode('utf-16-le', errors='strict')
    except UnicodeDecodeError:
        return None
    return len(prefix)+1


def introduced_diagnostics(baseline: CompilerResult, candidate: CompilerResult, original_partition=None, edited_partition=None):
    """Multiset subtraction, optionally bound to stable AST unit identities."""
    if not isinstance(baseline, CompilerResult) or not isinstance(candidate, CompilerResult):
        raise TypeError('Complete structured baseline and candidate compiler results are required')
    if 'UNKNOWN' in (baseline.status, candidate.status):
        raise ValueError('Unknown compiler evidence cannot establish an introduced-diagnostic delta')
    def key(diagnostic, partition, metadata):
        unit = None if partition is None else partition.unit_covering_position(diagnostic.line_1idx,
            _character_column(partition.source_text, diagnostic, metadata))
        return (unit, diagnostic.signature_key())
    remaining = Counter(key(d, original_partition, baseline.metadata) for d in baseline.diagnostics)
    introduced = []
    for diagnostic in candidate.diagnostics:
        item = key(diagnostic, edited_partition, candidate.metadata)
        if remaining[item]: remaining[item] -= 1
        else: introduced.append(diagnostic)
    return introduced


def find_newly_broken_frozen_units(orig_partition: PartitionedArtifact, edited_source: str, currently_editable,
                                   baseline_orig_diags: CompilerResult, sqlite_db_path=None, sqlite_conn_factory=None):
    """Locate candidate-specific diagnostics; returned units grant no permissions.

    The legacy function name is retained, but its result is structured and cannot
    be unpacked as an automatic set of units to unlock.
    """
    candidate = (run_pyright_diagnostics(edited_source) if orig_partition.domain == 'python'
                 else run_sql_diagnostics(edited_source, sqlite_db_path, sqlite_conn_factory))
    edited_partition = partition_artifact(edited_source, orig_partition.domain)
    if orig_partition.status != 'PASS' or edited_partition.status != 'PASS':
        return DiagnosticDelta('UNKNOWN', candidate.diagnostics, [], [], candidate.elapsed_ms,
                               ['Reliable source-unit correspondence is unavailable'])
    try:
        introduced = introduced_diagnostics(baseline_orig_diags, candidate, orig_partition, edited_partition)
    except (ValueError, TypeError) as exc:
        return DiagnosticDelta('UNKNOWN', candidate.diagnostics, [], [], candidate.elapsed_ms, [str(exc)])
    affected = set()
    for diagnostic in introduced:
        uid = edited_partition.unit_covering_position(diagnostic.line_1idx,
              _character_column(edited_source, diagnostic, candidate.metadata))
        if uid in orig_partition.unit_by_id and uid not in currently_editable:
            affected.add(uid)
    return DiagnosticDelta('VIOLATED' if any(d.severity == 'error' for d in introduced) else 'PASS',
                           candidate.diagnostics, introduced, sorted(affected), candidate.elapsed_ms)
