"""Declared concrete HCL attribute invariants, without cloud/provider claims."""
from __future__ import annotations

from ..semantic_contracts import VerificationResult, counterexample


def _path(value, path):
    for key in path:
        value = value[key]
    return value


def _literal(value):
    if isinstance(value, str): return "${" not in value and "%{" not in value
    # python-hcl2 converts fractional numbers to binary floats. Their decimal
    # precision is no longer available, so they are outside this checker's
    # exact literal model (including integral-looking floats such as 1.0).
    if type(value) in (bool, int) or value is None: return True
    if isinstance(value, list): return all(_literal(x) for x in value)
    if isinstance(value, dict): return all(_literal(x) for x in value.values())
    return False


def _literal_equal(first, second):
    """HCL booleans, strings, integer numbers, lists and objects remain typed."""
    if type(first) is not type(second): return False
    if isinstance(first, list):
        return len(first) == len(second) and all(_literal_equal(a, b) for a, b in zip(first, second))
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_literal_equal(first[k], second[k]) for k in first)
    return first == second


def verify_iac_contract(original, edited, contract, oracle_python=None, timeout=15):
    del oracle_python, timeout
    if contract["kind"] not in {"iac_invariant", "iac_expected"}:
        raise ValueError("Unsupported infrastructure contract kind")
    try:
        import hcl2
    except ImportError:
        return VerificationResult("UNKNOWN", "literal_hcl_contract", evidence={"error": "python-hcl2 unavailable"})
    assumptions = ["Only the named literal HCL attributes are compared; references and expressions are not evaluated.",
                   "Boolean values are distinct from numbers recursively. Only integer numeric literals are supported; parsed fractional/binary-float values return UNKNOWN.",
                   "This is a concrete configuration check, not Terraform plan/apply, provider semantics or deployed-state verification."]
    try:
        before, after = hcl2.loads(original), hcl2.loads(edited)
    except Exception as exc:
        return VerificationResult("VIOLATED", "literal_hcl_contract", assumptions,
                                  {"parse_error": str(exc)}, [counterexample(contract, "infrastructure_dependency_violation", {"parse_error": str(exc)})])
    try:
        actual = _path(after, contract["path"])
        expected = _path(before, contract["path"]) if contract["kind"] == "iac_invariant" else contract["expected"]
    except (KeyError, IndexError, TypeError) as exc:
        return VerificationResult("VIOLATED", "literal_hcl_contract", assumptions,
                                  {"missing_path": contract["path"]}, [counterexample(contract, "invalid_cross_unit_reference", {"path": contract["path"], "error": str(exc)})])
    if not _literal(actual) or not _literal(expected):
        return VerificationResult("UNKNOWN", "literal_hcl_contract", assumptions,
                                  {"path": contract["path"], "reason": "Interpolated/provider-dependent or fractional numeric values need a supported exact evaluation model"})
    equal = _literal_equal(actual, expected)
    return VerificationResult("TESTED" if equal else "VIOLATED", "literal_hcl_contract", assumptions,
                              {"path": contract["path"], "expected": expected, "actual": actual},
                              [] if equal else [counterexample(contract, "failed_engineering_invariant", {"path": contract["path"], "expected": expected, "actual": actual})])
