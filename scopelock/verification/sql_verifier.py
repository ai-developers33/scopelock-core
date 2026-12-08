"""Finite SQLite observation checks, explicitly not universal SQL equivalence."""
from __future__ import annotations

import json
import re
from ..semantic_contracts import VerificationResult, counterexample


def _observation_query(source, unit):
    if unit is None or unit == 'final_select':
        return source
    if not isinstance(unit, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', unit):
        raise ValueError('SQL observation requires a simple existing CTE identifier')
    from ..pdg import extract_pdg
    graph = extract_pdg(source, 'sql')
    if unit not in graph.units or unit == 'final_select':
        raise ValueError('Requested observed CTE does not exist')
    definitions = [graph.units[u].source_text for u in graph.unit_order if u != 'final_select']
    return 'WITH ' + ', '.join(definitions) + ' SELECT * FROM "' + unit + '"'


def _query(source, fixture, oracle_python, timeout):
    from ..experiments.sandbox import evaluate_isolated
    # The trusted fixture creates the database before candidate SQL is restricted
    # to SELECT/read/functions. ATTACH, writes, pragmas and extensions are denied.
    script = ("import sqlite3,json\n_connection=sqlite3.connect(':memory:')\n"
              f"_connection.executescript({fixture.get('setup', '')!r})\n"
              "_allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION,sqlite3.SQLITE_RECURSIVE}\n"
              "_connection.set_authorizer(lambda action,*rest: sqlite3.SQLITE_OK if action in _allowed else sqlite3.SQLITE_DENY)\n"
              "try:\n"
              f"    _cursor=_connection.execute({source!r},json.loads({json.dumps(fixture.get('params', []))!r}))\n"
              "    _rows=_cursor.fetchmany(10001)\n"
              "    _observation=({'unsupported_observation':'row limit exceeded'} if len(_rows)>10000 else\n"
              "                  {'rows':_rows,'columns':[d[0] for d in _cursor.description]})\n"
              "except BaseException as _error:\n"
              "    _observation={'error_type':type(_error).__name__,'error':str(_error)}\n"
              "print('SCOPELOCK_SQL_OBSERVATION='+json.dumps(_observation,allow_nan=False,sort_keys=True))\n")
    result = evaluate_isolated({"candidate": script, "fixture": {"kind": "probe"}},
                               timeout=timeout, python_executable=oracle_python)
    if not result.get("joint_success"):
        return None, result
    lines = [s for s in result.get("test_log", "").splitlines() if s.startswith("SCOPELOCK_SQL_OBSERVATION=")]
    if len(lines) != 1:
        return None, {**result, "error": "Missing/ambiguous SQL observation"}
    try:
        value = json.loads(lines[0].split("=", 1)[1])
        if "unsupported_observation" in value:
            return None, {**result, "error": value["unsupported_observation"]}
        return value, result
    except ValueError:
        return None, result


def _normalized(observation, ordered):
    if "rows" not in observation or ordered:
        return observation
    return {**observation, "rows": sorted(observation["rows"], key=lambda row: json.dumps(row, sort_keys=True, allow_nan=False))}


def verify_sql_contract(original, edited, contract, oracle_python=None, timeout=15):
    if contract["kind"] not in {"sql_equivalence", "sql_examples", "sql_schema"}:
        raise ValueError("Unsupported SQL contract kind")
    fixtures = contract["fixtures"]
    if not isinstance(fixtures, list) or not 1 <= len(fixtures) <= 100:
        raise ValueError("SQL contracts require 1 to 100 database fixtures")
    original_query = _observation_query(original, contract.get('unit'))
    edited_query = _observation_query(edited, contract.get('unit'))
    observations, failures, unknown = [], [], False
    for i, fixture in enumerate(fixtures):
        actual, new_run = _query(edited_query, fixture, oracle_python, timeout)
        if contract["kind"] == "sql_equivalence":
            expected, old_run = _query(original_query, fixture, oracle_python, timeout)
        elif contract["kind"] == "sql_schema":
            expected, old_run = {"columns": contract["columns"]}, None
        else:
            expected = {"rows": fixture["expected_rows"], "columns": fixture["expected_columns"]}
            old_run = None
        observations.append({"fixture": i, "expected": expected, "actual": actual,
                             "original_run": old_run, "edited_run": new_run})
        if actual is None or expected is None:
            unknown = True
        elif "error_type" in expected:
            unknown = True
        elif "error_type" in actual:
            failures.append(counterexample(contract, "broken_sql_column_reference" if "no such column" in str(actual) else "failed_engineering_invariant",
                                           {"fixture": i, "expected": expected, "actual": actual}))
        elif contract["kind"] == "sql_schema":
            if actual.get("columns") != expected["columns"]:
                failures.append(counterexample(contract, "signature_incompatibility", {"fixture": i, "expected": expected, "actual": actual}))
        elif _normalized(actual, contract.get("ordered", True)) != _normalized(expected, contract.get("ordered", True)):
            failures.append(counterexample(contract, "unexpected_observable_change", {"fixture": i, "expected": expected, "actual": actual}))
    return VerificationResult("VIOLATED" if failures else "UNKNOWN" if unknown else "TESTED", "isolated_sqlite_fixtures",
                              ["Only declared finite databases, SQLite semantics and exact JSON values are checked.",
                               "Duplicates are retained; row order is compared unless ordered=false. SQL NULL is represented as JSON null.",
                               "Passing examples does not prove equivalence for other database instances, collations, engines or external functions."],
                              {"fixture_count": len(fixtures), "observed_unit": contract.get('unit', 'final_select'),
                               "observations": observations}, failures)
