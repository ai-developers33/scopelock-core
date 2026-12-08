"""Explicit observation contracts and honest verification outcome aggregation."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

STATUSES = {"PROVED", "TESTED", "UNKNOWN", "VIOLATED"}


@dataclass
class VerificationResult:
    status: str
    method: str
    assumptions: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)
    counterexamples: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError("Unknown verification status")

    def to_dict(self):
        return asdict(self)


def combine_results(results: list[VerificationResult], method="declared_contracts") -> VerificationResult:
    """No contracts, or any unsupported contract, cannot establish preservation."""
    statuses = {r.status for r in results}
    status = ("VIOLATED" if "VIOLATED" in statuses else "UNKNOWN" if not results or "UNKNOWN" in statuses
              else "TESTED" if "TESTED" in statuses else "PROVED")
    return VerificationResult(status, method,
                              sorted({a for r in results for a in r.assumptions}),
                              {"contract_count": len(results), "results": [r.to_dict() for r in results]},
                              [c for r in results for c in r.counterexamples])


def counterexample(contract, category, evidence, affected_units=None):
    category = {"invalid_cross_unit_reference": "cross_unit_reference",
                "unexpected_observable_change": "observable_behavior_change",
                "failed_engineering_invariant": "engineering_invariant",
                "broken_sql_column_reference": "sql_column_reference",
                "infrastructure_dependency_violation": "infrastructure_dependency"}.get(category, category)
    return {"counterexample_id": str(contract["id"]) + ":" + category,
            "contract_id": contract["id"], "category": category,
            "affected_units": affected_units or ([contract["unit"]] if "unit" in contract else []),
            "evidence": {**evidence, "scope_note": "This candidate's failure does not prove that greater edit permission is necessary."},
            "scope_necessity": "candidate_specific"}


def validate_contracts(contracts):
    if not isinstance(contracts, list):
        raise ValueError("Contracts must be a list")
    ids = set()
    for c in contracts:
        if not isinstance(c, dict) or not isinstance(c.get("id"), str) or not c["id"]:
            raise ValueError("Every contract needs a nonempty string id")
        if c["id"] in ids:
            raise ValueError("Duplicate contract id")
        ids.add(c["id"])
        if c.get("role") not in {"target", "preservation", "repair"}:
            raise ValueError("Contract role must be target, preservation, or repair")
        if not isinstance(c.get("kind"), str):
            raise ValueError("Every contract needs a kind")
        fields = {
            'python_smt_equivalence': {'unit', 'inputs'},
            'python_smt_property': {'unit', 'inputs', 'postcondition'},
            'python_differential': {'unit', 'cases'},
            'python_examples': {'unit', 'cases'},
            'python_interface': {'unit', 'units', 'expected'},
            'interface_preservation': {'unit', 'units', 'expected'},
            'sql_equivalence': {'unit', 'fixtures', 'ordered'},
            'sql_examples': {'unit', 'fixtures', 'ordered'},
            'sql_schema': {'unit', 'fixtures', 'columns'},
            'iac_invariant': {'path'}, 'iac_expected': {'path', 'expected'},
        }
        if c['kind'] not in fields:
            raise ValueError('Unsupported contract kind: ' + c['kind'])
        unknown = set(c) - {'id', 'kind', 'role', 'metadata'} - fields[c['kind']]
        if unknown:
            raise ValueError('Unsupported normative contract fields: ' + ', '.join(sorted(unknown)))
        if 'inputs' in c:
            if not isinstance(c['inputs'], dict): raise ValueError('Input domains must be a mapping')
            for declaration in c['inputs'].values():
                if not isinstance(declaration, dict): raise ValueError('Invalid input domain')
                allowed = {'type'} if declaration.get('type') == 'bool' else {'type', 'min', 'max'}
                if set(declaration) != allowed: raise ValueError('Unsupported or incomplete input-domain constraints')
        if 'cases' in c:
            for case in c['cases']:
                allowed = {'args', 'kwargs'} | ({'expected', 'expected_error'} if c['kind'] == 'python_examples' else set())
                if not isinstance(case, dict) or set(case) - allowed: raise ValueError('Unsupported finite-case fields')
                if c['kind'] == 'python_examples' and (('expected' in case) == ('expected_error' in case)):
                    raise ValueError('Example must declare exactly one expected value or exception')
        if 'fixtures' in c:
            for fixture in c['fixtures']:
                allowed = {'setup', 'params'} | ({'expected_rows', 'expected_columns'} if c['kind'] == 'sql_examples' else set())
                if not isinstance(fixture, dict) or set(fixture) - allowed: raise ValueError('Unsupported SQL fixture fields')


def verify_contracts(original: str, edited: str, domain: str, contracts: list[dict],
                     oracle_python=None, timeout=15) -> list[VerificationResult]:
    validate_contracts(contracts)
    from .verification.python_verifier import verify_python_contract
    from .verification.sql_verifier import verify_sql_contract
    from .verification.iac_verifier import verify_iac_contract
    handlers = {"python": verify_python_contract, "sql": verify_sql_contract, "iac": verify_iac_contract}
    results = []
    for contract in contracts:
        try:
            if domain not in handlers:
                raise ValueError("Unsupported artifact domain")
            result = handlers[domain](original, edited, contract, oracle_python=oracle_python, timeout=timeout)
        except (ValueError, TypeError, KeyError, SyntaxError) as exc:
            result = VerificationResult("UNKNOWN", "invalid_or_unsupported_contract",
                                        evidence={"error": str(exc)})
        result.evidence["contract_id"] = contract["id"]
        result.evidence["role"] = contract["role"]
        results.append(result)
    return results
