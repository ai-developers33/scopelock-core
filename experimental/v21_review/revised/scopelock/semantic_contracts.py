"""Phase 4: Three-Level Semantic Non-Interference Certification (PROVED | TESTED | UNKNOWN | VIOLATED).

Audit Remediation (Items 1, 2, 4, 8, 11):
- Zero in-process `exec()` of candidate code: all differential testing runs in `sandbox_runner.py`.
- Full PEP 570 / PEP 3102 Python signature & call-site compatibility checks (including keyword arguments,
  renamed parameters, positional-only `/`, and newly introduced required keyword-only `*` parameters).
- Per-consumer Cut-Edge RVC discharge via `trusted_vc.py` (never caching across consumers with different
  keyword/positional call projections!).
- Sound isolation guard for disconnected frozen units (checks top-level execution hazards, global errors,
  reflection, shared state, and symbol shadowing before returning `PROVED`).
"""

from __future__ import annotations
import ast
import hashlib
import re
import sqlite3
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .pdg import EdgeType, ProgramDependenceGraph, extract_pdg
from .rvc_prover import CutEdgeRVCObligation, compile_and_discharge_python_cut_rvc
from .sandbox_runner import run_sandboxed_differential_batch
from .trusted_vc import (
    CallSiteProjection,
    _build_module_context,
    check_static_call_compatibility,
    verify_full_interface_compatibility,
)


class VerificationOutcome(str, Enum):
    """Strict 4-valued verification lattice: passing finite tests is NEVER mislabeled PROVED."""
    PROVED = "PROVED"
    TESTED = "TESTED"
    UNKNOWN = "UNKNOWN"
    VIOLATED = "VIOLATED"


@dataclass(frozen=True)
class ProtectedSpanRecord:
    span_index: int
    start_char: int
    end_char: int
    sha256_digest: str
    byte_length: int


@dataclass
class ThreeLevelVerificationReport:
    syntax_valid: bool
    syntax_error: str
    level1_structural_status: VerificationOutcome
    protected_spans_verified: int
    unauthorized_changed_units: Tuple[str, ...]
    actual_changed_units: Tuple[str, ...]
    level2_interface_status: VerificationOutcome
    interface_violations: List[str] = field(default_factory=list)
    level3_semantic_status: VerificationOutcome = VerificationOutcome.UNKNOWN
    per_unit_semantic_status: Dict[str, VerificationOutcome] = field(default_factory=dict)
    per_unit_proof_method: Dict[str, str] = field(default_factory=dict)
    semantic_counterexamples: List[Dict[str, object]] = field(default_factory=list)
    cut_edge_rvcs: List[CutEdgeRVCObligation] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "syntax_valid": self.syntax_valid,
            "syntax_error": self.syntax_error,
            "level1_structural_status": self.level1_structural_status.value,
            "protected_spans_verified": self.protected_spans_verified,
            "unauthorized_changed_units": list(self.unauthorized_changed_units),
            "actual_changed_units": list(self.actual_changed_units),
            "level2_interface_status": self.level2_interface_status.value,
            "interface_violations": list(self.interface_violations),
            "level3_semantic_status": self.level3_semantic_status.value,
            "per_unit_semantic_status": {k: v.value for k, v in self.per_unit_semantic_status.items()},
            "per_unit_proof_method": dict(self.per_unit_proof_method),
            "semantic_counterexamples": list(self.semantic_counterexamples),
            "cut_edge_rvcs": [r.to_dict() for r in self.cut_edge_rvcs],
            "assumptions": list(self.assumptions),
        }


def compute_protected_spans(pdg: ProgramDependenceGraph, authorized_region: Set[str]) -> List[ProtectedSpanRecord]:
    src = pdg.source_text
    editable = sorted(
        [(pdg.units[u].start_char, pdg.units[u].end_char) for u in pdg.unit_order if u in authorized_region],
        key=lambda x: x[0],
    )
    spans: List[ProtectedSpanRecord] = []
    cursor = 0
    for idx, (s, e) in enumerate(editable):
        seg = src[cursor:s].encode("utf-8")
        spans.append(
            ProtectedSpanRecord(
                span_index=idx,
                start_char=cursor,
                end_char=s,
                sha256_digest=hashlib.sha256(seg).hexdigest(),
                byte_length=len(seg),
            )
        )
        cursor = e
    tail = src[cursor:].encode("utf-8")
    spans.append(
        ProtectedSpanRecord(
            span_index=len(spans),
            start_char=cursor,
            end_char=len(src),
            sha256_digest=hashlib.sha256(tail).hexdigest(),
            byte_length=len(tail),
        )
    )
    return spans


def _differential_test_python_units_sandboxed(
    orig_source: str,
    edited_source: str,
    target_units: List[str],
    orig_pdg: ProgramDependenceGraph,
    require_exact_output_equality: Dict[str, bool],
) -> Tuple[Dict[str, VerificationOutcome], Dict[str, str], List[Dict[str, object]]]:
    """Execute differential tests inside `sandbox_runner.py` (credential-scrubbed, Drive-isolated subprocess)."""
    outcomes: Dict[str, VerificationOutcome] = {}
    methods: Dict[str, str] = {}
    cex_list: List[Dict[str, object]] = []

    scalar_ints = [-250, -7, -1, 0, 1, 2, 10, 99, 500, 1050, 10000]
    str_vals = ["standard", "vip", "gold"]

    batch_items: List[Dict[str, Any]] = []
    overflow_units: List[str] = []

    for idx, uid in enumerate(target_units):
        if idx >= 64:
            overflow_units.append(uid)
            continue
        unit = orig_pdg.units[uid]
        exact_eq = require_exact_output_equality.get(uid, True)
        if unit.unit_kind != "function":
            batch_items.append(
                {
                    "unit_id": uid,
                    "unit_kind": unit.unit_kind,
                    "symbol": unit.exported_symbols[0] if unit.exported_symbols else uid,
                    "exact_eq": exact_eq,
                    "calls": [],
                }
            )
            continue

        arity = unit.required_arity
        calls: List[Dict[str, Any]] = []
        if arity == 0:
            calls = [{"args": [], "kwargs": {}}]
        elif arity == 1:
            calls = [{"args": [v], "kwargs": {}} for v in scalar_ints] + [{"args": [s], "kwargs": {}} for s in str_vals]
        elif arity == 2:
            calls = [{"args": [v, 2], "kwargs": {}} for v in scalar_ints[:6]] + [
                {"args": [v, "gold"], "kwargs": {}} for v in scalar_ints[:3]
            ]
        elif arity == 3:
            calls = [{"args": [v, 2, 10], "kwargs": {}} for v in scalar_ints[:5]]
        else:
            calls = [{"args": [10] * arity, "kwargs": {}}, {"args": [0] * arity, "kwargs": {}}]

        batch_items.append(
            {
                "unit_id": uid,
                "unit_kind": "function",
                "symbol": uid,
                "exact_eq": exact_eq,
                "calls": calls,
            }
        )

    if batch_items:
        ok_sbx, reports, sbx_err = run_sandboxed_differential_batch(orig_source, edited_source, batch_items)
        if not ok_sbx:
            for it in batch_items:
                uid = str(it["unit_id"])
                outcomes[uid] = VerificationOutcome.VIOLATED if "Module load error (edit)" in sbx_err else VerificationOutcome.UNKNOWN
                methods[uid] = "sandbox_module_load_failure"
            cex_list.append({"category": "sandbox_module_exec_error", "detail": sbx_err})
        else:
            for it in batch_items:
                uid = str(it["unit_id"])
                rep = reports.get(uid, {})
                st = str(rep.get("status", "UNKNOWN"))
                cnt = int(rep.get("tested_count", 0))
                if st == "VIOLATED":
                    outcomes[uid] = VerificationOutcome.VIOLATED
                    methods[uid] = "sandbox_differential_counterexample"
                    if rep.get("cex"):
                        cex_list.append(dict(rep["cex"]))
                elif st == "TESTED" and cnt > 0 and not orig_pdg.has_unknown_affecting(uid):
                    outcomes[uid] = VerificationOutcome.TESTED
                    methods[uid] = (
                        f"sandbox_differential_equivalence_tested(n={cnt})"
                        if it["exact_eq"]
                        else f"sandbox_downstream_contract_tested(n={cnt})"
                    )
                else:
                    outcomes[uid] = VerificationOutcome.UNKNOWN
                    methods[uid] = "insufficient_domain_inputs_or_unresolved_effects"

    for uid in overflow_units:
        # Never claim TESTED on units not actually executed in the differential batch!
        outcomes[uid] = VerificationOutcome.UNKNOWN
        methods[uid] = "untested_batch_cap_unknown"

    return outcomes, methods, cex_list


def _verify_sql_equivalence(
    orig_pdg: ProgramDependenceGraph,
    edit_pdg: ProgramDependenceGraph,
    protected_units: List[str],
    authorized_region: Set[str],
    explicit_protected_sinks: Set[str],
    sql_db_builder: Optional[Callable[[], sqlite3.Connection]] = None,
) -> Tuple[Dict[str, VerificationOutcome], Dict[str, str], List[Dict[str, object]]]:
    outcomes: Dict[str, VerificationOutcome] = {}
    methods: Dict[str, str] = {}
    cex_list: List[Dict[str, object]] = []

    conn: Optional[sqlite3.Connection] = sql_db_builder() if sql_db_builder is not None else None
    try:
        for uid in protected_units:
            if uid not in edit_pdg.units:
                outcomes[uid] = VerificationOutcome.VIOLATED
                methods[uid] = "missing_sql_unit"
                cex_list.append({"unit": uid, "detail": "Protected SQL CTE/query deleted"})
                continue

            anc = orig_pdg.ancestors_of(uid)
            depends_on_edit = bool(anc & authorized_region)
            byte_identical = orig_pdg.units[uid].source_text.strip() == edit_pdg.units[uid].source_text.strip()
            if byte_identical and not depends_on_edit and not orig_pdg.has_unknown_affecting(uid):
                outcomes[uid] = VerificationOutcome.PROVED
                methods[uid] = "relational_lineage_isolation_proof(Anc_cap_R=empty)"
                continue

            if conn is not None:
                if uid == "final_select":
                    q_o, q_e = orig_pdg.source_text, edit_pdg.source_text
                else:
                    orig_ctes = [
                        f"{c} AS ({orig_pdg.units[c].source_text.split('(', 1)[1].rsplit(')', 1)[0]})"
                        for c in orig_pdg.unit_order
                        if c != "final_select" and orig_pdg.unit_order.index(c) <= orig_pdg.unit_order.index(uid)
                    ]
                    edit_ctes = [
                        f"{c} AS ({edit_pdg.units[c].source_text.split('(', 1)[1].rsplit(')', 1)[0]})"
                        for c in edit_pdg.unit_order
                        if c != "final_select" and edit_pdg.unit_order.index(c) <= edit_pdg.unit_order.index(uid)
                    ]
                    q_o = f"WITH {', '.join(orig_ctes)} SELECT * FROM {uid} ORDER BY 1;"
                    q_e = f"WITH {', '.join(edit_ctes)} SELECT * FROM {uid} ORDER BY 1;"
                try:
                    cur_o = conn.execute(q_o)
                    rows_o = cur_o.fetchall()
                    cols_o = [d[0] for d in (cur_o.description or [])]
                    cur_e = conn.execute(q_e)
                    rows_e = cur_e.fetchall()
                    cols_e = [d[0] for d in (cur_e.description or [])]
                    if (not depends_on_edit or uid in explicit_protected_sinks) and rows_o != rows_e:
                        outcomes[uid] = VerificationOutcome.VIOLATED
                        methods[uid] = "sqlite_differential_mismatch"
                        cex_list.append({"unit": uid, "orig_rows": rows_o[:2], "edit_rows": rows_e[:2]})
                    elif cols_o != cols_e:
                        outcomes[uid] = VerificationOutcome.VIOLATED
                        methods[uid] = "sqlite_schema_column_mismatch"
                        cex_list.append({"unit": uid, "orig_cols": cols_o, "edit_cols": cols_e})
                    else:
                        outcomes[uid] = VerificationOutcome.TESTED
                        methods[uid] = f"sqlite_differential_verified(rows={len(rows_e)})"
                except Exception as exc:
                    outcomes[uid] = VerificationOutcome.VIOLATED
                    methods[uid] = "sqlite_execution_error"
                    cex_list.append({"unit": uid, "sql_error": str(exc)})
            else:
                outcomes[uid] = VerificationOutcome.UNKNOWN
                methods[uid] = "upstream_modified_without_db_instance"
    finally:
        if conn is not None:
            conn.close()

    return outcomes, methods, cex_list


def _verify_iac_invariants(
    orig_pdg: ProgramDependenceGraph,
    edit_pdg: ProgramDependenceGraph,
    protected_units: List[str],
    authorized_region: Set[str],
) -> Tuple[Dict[str, VerificationOutcome], Dict[str, str], List[Dict[str, object]]]:
    outcomes: Dict[str, VerificationOutcome] = {}
    methods: Dict[str, str] = {}
    cex_list: List[Dict[str, object]] = []

    all_exported: Set[str] = set()
    for u in edit_pdg.unit_order:
        all_exported.update(edit_pdg.units[u].exported_symbols)

    for uid in protected_units:
        if uid not in edit_pdg.units:
            outcomes[uid] = VerificationOutcome.VIOLATED
            methods[uid] = "missing_iac_resource"
            cex_list.append({"unit": uid, "detail": "Protected IaC block removed"})
            continue

        u_orig = orig_pdg.units[uid]
        u_edit = edit_pdg.units[uid]
        if u_orig.source_text.strip() != u_edit.source_text.strip():
            outcomes[uid] = VerificationOutcome.VIOLATED
            methods[uid] = "unauthorized_iac_mutation"
            cex_list.append({"unit": uid, "detail": "Protected IaC resource text mutated"})
            continue

        broken_refs: List[str] = []
        for m in re.finditer(r"\$\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}", u_edit.source_text):
            full_attr = f"{m.group(1)}.{m.group(2)}.{m.group(3)}"
            base_res = f"{m.group(1)}.{m.group(2)}"
            if base_res in orig_pdg.units and full_attr not in all_exported:
                broken_refs.append(full_attr)

        if broken_refs:
            outcomes[uid] = VerificationOutcome.VIOLATED
            methods[uid] = "dangling_iac_attribute_reference"
            cex_list.append({"unit": uid, "broken_references": broken_refs})
            continue

        anc = orig_pdg.ancestors_of(uid)
        if not (anc & authorized_region) and not orig_pdg.has_unknown_affecting(uid):
            outcomes[uid] = VerificationOutcome.PROVED
            methods[uid] = "declarative_resource_isolation_proof(Anc_cap_R=empty)"
        else:
            outcomes[uid] = VerificationOutcome.TESTED
            methods[uid] = "declarative_attribute_contract_verified"

    return outcomes, methods, cex_list


def verify_three_level_preservation(
    orig_source: str,
    edited_source: str,
    domain: str,
    authorized_region: Set[str],
    interface_locked_units: Optional[Set[str]] = None,
    adapter_units: Optional[Set[str]] = None,
    explicit_protected_sinks: Optional[Set[str]] = None,
    sql_db_builder: Optional[Callable[[], sqlite3.Connection]] = None,
    prover_backend: str = "auto",
) -> ThreeLevelVerificationReport:
    """Execute Level 1 (Structural), Level 2 (Interface), and Level 3 (Semantic) certification."""
    interface_locked_units = interface_locked_units or set()
    adapter_units = adapter_units or set()
    explicit_protected_sinks = explicit_protected_sinks or set()
    orig_pdg = extract_pdg(orig_source, domain)

    assumptions = [
        "Static lexical scoping over declared module/query/topology namespace.",
        "Absence of external runtime monkey-patching outside analyzed artifact source.",
        "SMT-LIB2 QF_LIA/UF cut-edge proofs apply over int/bool arithmetic domains; unsupported Python constructs classify as UNKNOWN.",
    ]
    if orig_pdg.unresolved_diagnostics:
        assumptions.extend([f"Unresolved diagnostic noted: {d}" for d in orig_pdg.unresolved_diagnostics])

    syntax_valid = True
    syntax_err = ""
    edit_pdg: Optional[ProgramDependenceGraph] = None
    tree_o_py: Optional[ast.Module] = None
    tree_e_py: Optional[ast.Module] = None

    try:
        if domain == "python":
            tree_o_py = ast.parse(orig_source)
            tree_e_py = ast.parse(edited_source)
            # ast.parse alone accepts compiler-invalid nonlocal/global/control flow.
            compile(tree_o_py, "<original-static-check>", "exec")
            compile(tree_e_py, "<edited-static-check>", "exec")
        elif domain == "sql":
            if "select" not in edited_source.lower():
                raise SyntaxError("Missing SELECT clause in edited SQL")
            if sql_db_builder is not None:
                conn = sql_db_builder()
                try:
                    conn.execute(f"EXPLAIN QUERY PLAN {edited_source}")
                finally:
                    conn.close()
        elif domain == "iac":
            depth = 0
            in_s = False
            for idx, ch in enumerate(edited_source):
                if ch == '"' and (idx == 0 or edited_source[idx - 1] != "\\"):
                    in_s = not in_s
                elif not in_s:
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth < 0:
                            raise SyntaxError("Unmatched '}' in HCL/Terraform topology")
            if depth != 0 or in_s:
                raise SyntaxError("Unbalanced braces or quotes in HCL/Terraform topology")
        edit_pdg = extract_pdg(edited_source, domain)
    except Exception as exc:
        syntax_valid = False
        syntax_err = f"{type(exc).__name__}: {exc}"

    if not syntax_valid or edit_pdg is None:
        return ThreeLevelVerificationReport(
            syntax_valid=False,
            syntax_error=syntax_err,
            level1_structural_status=VerificationOutcome.VIOLATED,
            protected_spans_verified=0,
            unauthorized_changed_units=(),
            actual_changed_units=(),
            level2_interface_status=VerificationOutcome.VIOLATED,
            interface_violations=[syntax_err],
            level3_semantic_status=VerificationOutcome.VIOLATED,
            assumptions=assumptions,
        )

    protected_units = [u for u in orig_pdg.unit_order if u not in authorized_region]
    unauthorized_changed: List[str] = []
    actual_changed: List[str] = []

    # This revision supports replacements of existing units, not namespace growth,
    # deletion, reordering or duplicate ownership. Such edits need a richer policy.
    if orig_pdg.unit_order != edit_pdg.unit_order:
        unauthorized_changed.extend(sorted(set(orig_pdg.unit_order) ^ set(edit_pdg.unit_order)))
        unauthorized_changed.append("<unit-partition-changed>")
    if domain == "python" and tree_o_py is not None and tree_e_py is not None:
        for tree in (tree_o_py, tree_e_py):
            names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            if len(names) != len(set(names)):
                unauthorized_changed.append("<duplicate-top-level-owner>")

    # Check if explicit_protected_sinks were violated by authorized_region itself!
    for p_sink in sorted(explicit_protected_sinks):
        if p_sink in authorized_region and p_sink in orig_pdg.units:
            if p_sink not in edit_pdg.units or orig_pdg.units[p_sink].source_text != edit_pdg.units[p_sink].source_text:
                unauthorized_changed.append(p_sink)

    for u in orig_pdg.unit_order:
        if u not in edit_pdg.units:
            if u not in authorized_region:
                unauthorized_changed.append(u)
            else:
                actual_changed.append(u)
        else:
            if orig_pdg.units[u].source_text != edit_pdg.units[u].source_text:
                actual_changed.append(u)
                if u not in authorized_region:
                    unauthorized_changed.append(u)

    protected_spans = compute_protected_spans(orig_pdg, authorized_region)
    spans_ok = True
    reconstructed = []
    cursor = 0
    for unit in sorted((orig_pdg.units[u] for u in authorized_region if u in orig_pdg.units), key=lambda u: u.start_char):
        reconstructed.append(orig_source[cursor:unit.start_char])
        if unit.unit_id not in edit_pdg.units:
            spans_ok = False
        else:
            reconstructed.append(edit_pdg.units[unit.unit_id].source_text)
        cursor = unit.end_char
    reconstructed.append(orig_source[cursor:])
    if "".join(reconstructed) != edited_source:
        spans_ok = False
    if protected_spans:
        p0 = orig_source[protected_spans[0].start_char : protected_spans[0].end_char]
        pm = orig_source[protected_spans[-1].start_char : protected_spans[-1].end_char]
        if (p0 and not edited_source.startswith(p0)) or (pm and not edited_source.endswith(pm)):
            spans_ok = False

    search_cursor = 0
    verified_span_cnt = 0
    for sp in protected_spans:
        seg_text = orig_source[sp.start_char : sp.end_char]
        if not seg_text:
            verified_span_cnt += 1
            continue
        found_at = edited_source.find(seg_text, search_cursor)
        if found_at == -1:
            spans_ok = False
            break
        verified_span_cnt += 1
        search_cursor = found_at + len(seg_text)

    l1_status = (
        VerificationOutcome.PROVED
        if (not unauthorized_changed and spans_ok)
        else VerificationOutcome.VIOLATED
    )

    # Level-2 Interface Verification (Full PEP 570/3102 keyword, posonly, kwonly, and call-site check!)
    interface_violations: List[str] = []
    fn_o_ast: Dict[str, ast.FunctionDef] = {}
    fn_e_ast: Dict[str, ast.FunctionDef] = {}
    if domain == "python" and tree_o_py is not None and tree_e_py is not None:
        fn_o_ast = {n.name: n for n in tree_o_py.body if isinstance(n, ast.FunctionDef)}
        fn_e_ast = {n.name: n for n in tree_e_py.body if isinstance(n, ast.FunctionDef)}

    for u in orig_pdg.unit_order:
        if u in protected_units or u in interface_locked_units:
            if u not in edit_pdg.units:
                interface_violations.append(f"Missing required unit '{u}'")
                continue
            uo = orig_pdg.units[u]
            ue = edit_pdg.units[u]
            if domain == "python" and uo.unit_kind == "function":
                if u in fn_o_ast and u in fn_e_ast:
                    if_errs = verify_full_interface_compatibility(fn_o_ast[u], fn_e_ast[u])
                    interface_violations.extend(if_errs)
                if u in protected_units and uo.source_text != ue.source_text:
                    interface_violations.append(f"Protected unit '{u}' source/signature altered")
            else:
                missing_exports = set(uo.exported_symbols) - set(ue.exported_symbols)
                if missing_exports:
                    interface_violations.append(
                        f"Missing exported schema/attributes on '{u}': {sorted(missing_exports)}"
                    )

    if domain == "python":
        for u_caller, u_obj in edit_pdg.units.items():
            for sub in ast.walk(ast.parse(u_obj.source_text)):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    callee = sub.func.id
                    if callee in fn_e_ast:
                        has_star = any(isinstance(a, ast.Starred) for a in sub.args)
                        has_kwstar = any(kw.arg is None for kw in sub.keywords)
                        if not has_star and not has_kwstar:
                            proj = CallSiteProjection(
                                num_positional=len(sub.args),
                                keyword_names=tuple(str(kw.arg) for kw in sub.keywords),
                            )
                            b_st, b_rsn = check_static_call_compatibility(fn_e_ast[callee], proj)
                            if b_st == "VIOLATED":
                                interface_violations.append(
                                    f"Call site in '{u_caller}' incompatible with '{callee}': {b_rsn}"
                                )

    l2_status = VerificationOutcome.PROVED if not interface_violations else VerificationOutcome.VIOLATED

    per_unit_sem: Dict[str, VerificationOutcome] = {}
    per_unit_method: Dict[str, str] = {}
    sem_cex: List[Dict[str, object]] = []
    cut_rvcs: List[CutEdgeRVCObligation] = []

    if l1_status == VerificationOutcome.VIOLATED or l2_status == VerificationOutcome.VIOLATED:
        l3_status = VerificationOutcome.VIOLATED
    elif not protected_units:
        l3_status = VerificationOutcome.PROVED
    elif domain == "python":
        assert tree_o_py is not None and tree_e_py is not None
        ctx_o = _build_module_context(tree_o_py)
        ctx_e = _build_module_context(tree_e_py)
        module_top_hazard = (
            ctx_o.has_unmodeled_toplevel_exec
            or ctx_e.has_unmodeled_toplevel_exec
            or ctx_o.global_def_err != "false"
            or ctx_e.global_def_err != "false"
        )
        # No alias/effect model supports object operations here. A method such as
        # list.sort can alter a disconnected protected observer without changing
        # a direct call graph edge. Treat all such operations as UNKNOWN.
        for tree in (tree_o_py, tree_e_py):
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in authorized_region:
                    if any(isinstance(n, (ast.Attribute, ast.Subscript, ast.Global, ast.Nonlocal,
                                          ast.Delete, ast.Import, ast.ImportFrom, ast.Yield, ast.YieldFrom,
                                          ast.Await, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                          ast.GeneratorExp)) for n in ast.walk(node)):
                        module_top_hazard = True
                    if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)) or node.decorator_list:
                        module_top_hazard = True
        new_top_symbols = set(edit_pdg.units.keys()) - set(orig_pdg.units.keys())

        need_diff_test: List[str] = []
        exact_eq_map: Dict[str, bool] = {}

        # Discharge Cut-Edge RVCs individually per `(u_prod -> v_cons)` over `v_cons`'s actual call projections!
        for u_prod in sorted(authorized_region):
            if u_prod not in orig_pdg.units or orig_pdg.units[u_prod].unit_kind != "function":
                continue
            leg_arity = orig_pdg.units[u_prod].required_arity
            for v_cons in sorted(orig_pdg.all_direct_neighbors(u_prod)):
                if v_cons not in protected_units:
                    continue
                ob = compile_and_discharge_python_cut_rvc(
                    orig_module_source=orig_source,
                    edit_module_source=edited_source,
                    producer_unit=u_prod,
                    consumer_unit=v_cons,
                    legacy_arity=leg_arity,
                    prover_backend=prover_backend,
                )
                cut_rvcs.append(ob)
                if ob.status == "VIOLATED":
                    sem_cex.append(
                        {
                            "unit": v_cons,
                            "upstream_producer": u_prod,
                            "rvc_violation": ob.proof_engine,
                            "witness": ob.counterexample_witness,
                        }
                    )

        reachable_from_edit = orig_pdg.reachable_from(authorized_region)
        unknown_sources = {
            u for u in orig_pdg.unit_order
            if orig_pdg.units[u].effects.has_dynamic_reflection or orig_pdg.units[u].effects.unresolved_references
        } | {
            u for u in edit_pdg.unit_order
            if u in authorized_region
            and (edit_pdg.units[u].effects.has_dynamic_reflection or edit_pdg.units[u].effects.unresolved_references)
        } | {e.target for e in orig_pdg.edges if e.edge_type == EdgeType.UNKNOWN_UNRESOLVED}
        unknown_reach = orig_pdg.reachable_from(unknown_sources) if unknown_sources else set()

        # Detect any shared global state written by `authorized_region` in either Y_0 or Y'
        mutated_globals_by_R: Set[str] = set()
        for u_r in authorized_region:
            if u_r in orig_pdg.units:
                mutated_globals_by_R.update(orig_pdg.units[u_r].effects.writes_globals)
            if u_r in edit_pdg.units:
                mutated_globals_by_R.update(edit_pdg.units[u_r].effects.writes_globals)

        for uid in protected_units:
            depends_on_edit = (uid in reachable_from_edit)
            anc = orig_pdg.ancestors_of(uid) if depends_on_edit else {uid}
            edited_anc = anc & authorized_region

            reads_mutated_global = any(
                bool(set(orig_pdg.units[a_u].effects.reads_globals) & mutated_globals_by_R)
                or bool(set(orig_pdg.units[a_u].effects.writes_globals) & mutated_globals_by_R)
                for a_u in (anc - authorized_region)
                if a_u in orig_pdg.units
            )
            has_shared_mutation = reads_mutated_global or any(
                e.edge_type == EdgeType.SHARED_STATE and e.source in authorized_region
                for a_u in (anc - authorized_region)
                for e in orig_pdg.incoming_edges(a_u)
            )
            has_shadowing = False
            if new_top_symbols and uid in edit_pdg.units:
                loaded_names = {
                    n.id for n in ast.walk(ast.parse(edit_pdg.units[uid].source_text))
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                }
                if loaded_names & new_top_symbols:
                    has_shadowing = True

            if module_top_hazard or (uid in unknown_reach) or has_shared_mutation or has_shadowing:
                per_unit_sem[uid] = VerificationOutcome.UNKNOWN
                per_unit_method[uid] = "unsupported_effect_or_scope_model"
            elif not depends_on_edit:
                if orig_pdg.units[uid].source_text == edit_pdg.units[uid].source_text:
                    per_unit_sem[uid] = VerificationOutcome.PROVED
                    per_unit_method[uid] = "non_interference_isolation+byte_identical_proof"
                else:
                    per_unit_sem[uid] = VerificationOutcome.VIOLATED
                    per_unit_method[uid] = "unauthorized_frozen_mutation"
            else:
                # Compositional Cut Non-Interference across connected frozen cone `F_cone = anc \ authorized_region`:
                # EVERY edge from `edited_anc` into `F_cone` MUST have a PROVED CutEdgeRVCObligation!
                f_cone = anc - authorized_region
                required_boundary_pairs = {
                    (u_p, v_c)
                    for u_p in edited_anc
                    for v_c in orig_pdg.all_direct_neighbors(u_p)
                    if v_c in f_cone
                }
                rvc_lookup = {(ob.producer_unit, ob.consumer_unit): ob for ob in cut_rvcs}
                cone_obs = [rvc_lookup[pair] for pair in sorted(required_boundary_pairs) if pair in rvc_lookup]

                req_exact = True
                if req_exact and any(ob.status == "VIOLATED" for ob in cone_obs):
                    per_unit_sem[uid] = VerificationOutcome.VIOLATED
                    per_unit_method[uid] = "cut_edge_rvc_refuted"
                elif not required_boundary_pairs or len(cone_obs) != len(required_boundary_pairs) or any(ob.status == "UNKNOWN" for ob in cone_obs):
                    per_unit_sem[uid] = VerificationOutcome.UNKNOWN
                    per_unit_method[uid] = "unsupported_or_incomplete_cut_semantics"
                elif (
                    required_boundary_pairs
                    and len(cone_obs) == len(required_boundary_pairs)
                    and all(ob.status == "PROVED" for ob in cone_obs)
                ):
                    per_unit_sem[uid] = VerificationOutcome.PROVED
                    per_unit_method[uid] = f"compositional_cut_rvc_proof({cone_obs[0].proof_engine})"
                else:
                    need_diff_test.append(uid)
                    exact_eq_map[uid] = req_exact

        if need_diff_test:
            d_out, d_meth, d_cex = _differential_test_python_units_sandboxed(
                orig_source, edited_source, need_diff_test, orig_pdg, exact_eq_map
            )
            for uid in need_diff_test:
                has_u_hazard = (
                    module_top_hazard
                    or (uid in unknown_reach)
                    or orig_pdg.has_unknown_affecting(uid)
                )
                if has_u_hazard and d_out[uid] != VerificationOutcome.VIOLATED:
                    per_unit_sem[uid] = VerificationOutcome.UNKNOWN
                    per_unit_method[uid] = "capped_unknown_due_to_hazard_or_unresolved_edge"
                else:
                    per_unit_sem[uid] = d_out[uid]
                    per_unit_method[uid] = d_meth[uid]
            sem_cex.extend(d_cex)

        statuses = set(per_unit_sem.values())
        if VerificationOutcome.VIOLATED in statuses:
            l3_status = VerificationOutcome.VIOLATED
        elif VerificationOutcome.UNKNOWN in statuses:
            l3_status = VerificationOutcome.UNKNOWN
        elif VerificationOutcome.TESTED in statuses:
            l3_status = VerificationOutcome.TESTED
        else:
            l3_status = VerificationOutcome.PROVED

    elif domain == "sql":
        per_unit_sem, per_unit_method, sem_cex = _verify_sql_equivalence(
            orig_pdg, edit_pdg, protected_units, authorized_region, explicit_protected_sinks, sql_db_builder=sql_db_builder
        )
        statuses = set(per_unit_sem.values())
        if VerificationOutcome.VIOLATED in statuses:
            l3_status = VerificationOutcome.VIOLATED
        elif VerificationOutcome.UNKNOWN in statuses:
            l3_status = VerificationOutcome.UNKNOWN
        elif VerificationOutcome.TESTED in statuses:
            l3_status = VerificationOutcome.TESTED
        else:
            l3_status = VerificationOutcome.PROVED

    else:
        per_unit_sem, per_unit_method, sem_cex = _verify_iac_invariants(
            orig_pdg, edit_pdg, protected_units, authorized_region
        )
        statuses = set(per_unit_sem.values())
        if VerificationOutcome.VIOLATED in statuses:
            l3_status = VerificationOutcome.VIOLATED
        elif VerificationOutcome.UNKNOWN in statuses:
            l3_status = VerificationOutcome.UNKNOWN
        elif VerificationOutcome.TESTED in statuses:
            l3_status = VerificationOutcome.TESTED
        else:
            l3_status = VerificationOutcome.PROVED

    return ThreeLevelVerificationReport(
        syntax_valid=True,
        syntax_error="",
        level1_structural_status=l1_status,
        protected_spans_verified=verified_span_cnt,
        unauthorized_changed_units=tuple(unauthorized_changed),
        actual_changed_units=tuple(actual_changed),
        level2_interface_status=l2_status,
        interface_violations=interface_violations,
        level3_semantic_status=l3_status,
        per_unit_semantic_status=per_unit_sem,
        per_unit_proof_method=per_unit_method,
        semantic_counterexamples=sem_cex,
        cut_edge_rvcs=cut_rvcs,
        assumptions=assumptions,
    )
