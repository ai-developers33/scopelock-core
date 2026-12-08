"""Standalone Zero-Analyzer Proof-Carrying Code (PCC) Verification Kernel (Audit Items 1, 2, 3, 4).

Depends ONLY on Python's standard library (`ast`, `hashlib`, `re`, `typing`) and `trusted_vc.py`
(zero imports from `pdg`, `closure`, `region_optimizer`, `semantic_cut`, or `adaptive_closure`).

Security & Soundness Properties Enforced Independently Inside This Kernel:
1. Complete Protected-Span & Splice Coverage (`PCC-03`, `PCC-04`):
   - Independently partitions `orig_source` and `edited_source` into units, validates `authorized_editable_region`
     and `protected_sinks`, recomputes the exact byte-complement `expected_protected_spans` covering 100% of
     bytes outside `authorized_editable_region`, rejects hash-only or partial-span certificates, and verifies
     exact prefix/suffix/interior frozen unit preservation without unauthorized injected declarations.
2. Complete Cut-Edge & Frozen-Unit Obligation Coverage (`PCC-05`):
   - Independently extracts the call/symbol/global dependency graph inside the kernel, requiring every frozen
     unit `v in F` and every active cut edge `(u in R -> v in F)` to be accounted for in the certificate.
3. Trusted Internal VC Construction & Zero Generator-SMT Trust (`PCC-06`, `PCC-07`, `PCC-08`):
   - NEVER trusts generator-supplied SMT-LIB2 assertions and NEVER swallows AST extraction exceptions (`except: pass`).
   - Independently constructs and discharges every Cut-Edge VC via `compile_and_prove_trusted_python_cut_vc`,
     cross-checking that any certificate-recorded `smtlib2_script` matches the kernel's own generated VC,
     and rejecting any `PROVED` / `CERTIFIED_PROVED` claim whenever any obligation is `TESTED`, `UNKNOWN`, or `VIOLATED`.
"""

from __future__ import annotations
import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .trusted_vc import (
    _build_module_context,
    compile_and_prove_trusted_python_cut_vc,
    verify_full_interface_compatibility,
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class _KernelUnit:
    unit_id: str
    kind: str
    start_char: int
    end_char: int
    source_text: str
    defined_symbols: Tuple[str, ...]
    referenced_symbols: Tuple[str, ...]
    mutated_globals: Tuple[str, ...]
    has_reflection_or_wildcard: bool


_REFLECTION_NAMES = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals"}
_PY_BUILTINS = {
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "dict", "dir", "divmod",
    "enumerate", "Exception", "ValueError", "TypeError", "KeyError", "RuntimeError",
    "filter", "float", "format", "frozenset", "hasattr", "hash", "hex", "id", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next",
    "object", "oct", "ord", "pow", "property", "range", "repr", "reversed", "round",
    "set", "slice", "sorted", "staticmethod", "classmethod", "str", "sum", "super",
    "tuple", "type", "vars", "zip", "True", "False", "None", "math", "re", "json",
    "Optional", "List", "Dict", "Set", "Tuple", "Any", "Union", "Callable", "Iterable",
}


def _line_offsets(text: str) -> List[int]:
    offs = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            offs.append(i + 1)
    return offs


def _kernel_partition_python(source: str) -> Tuple[List[_KernelUnit], bool, Set[str]]:
    """Independently partition Python module into top-level units inside the trusted kernel."""
    tree = ast.parse(source)
    compile(tree, "<pcc-static-check>", "exec")
    offs = _line_offsets(source)
    lines = source.splitlines(keepends=True)

    units: List[_KernelUnit] = []
    has_wildcard_or_top_side_effect = False
    imported_syms: Set[str] = set()
    state_sym_to_uid: Dict[str, str] = {}
    all_known_defs: Set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.Import):
            has_wildcard_or_top_side_effect = True
            for al in node.names:
                imported_syms.add((al.asname or al.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            has_wildcard_or_top_side_effect = True
            for al in node.names:
                if al.name == "*":
                    has_wildcard_or_top_side_effect = True
                else:
                    imported_syms.add(al.asname or al.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            t_names: List[str] = []
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        t_names.append(t.id)
                    else:
                        has_wildcard_or_top_side_effect = True
            elif isinstance(node.target, ast.Name):
                t_names.append(node.target.id)
            if t_names:
                uid = f"state:{t_names[0]}"
                for sym in t_names:
                    state_sym_to_uid[sym] = uid
                    all_known_defs.add(sym)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            all_known_defs.add(node.name)

    known_universe = all_known_defs | imported_syms | _PY_BUILTINS

    for idx, node in enumerate(tree.body):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
            continue
        if idx == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            t_names = []
            if isinstance(node, ast.Assign):
                t_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node.target, ast.Name):
                t_names = [node.target.id]
            if not t_names:
                has_wildcard_or_top_side_effect = True
                continue
            uid = f"state:{t_names[0]}"
            s_ln = node.lineno - 1
            e_ln = getattr(node, "end_lineno", node.lineno)
            s_c = offs[s_ln]
            e_c = offs[e_ln] if e_ln < len(offs) else len(source)
            u_src = "".join(lines[s_ln:e_ln])
            refs: Set[str] = set()
            val_node = node.value
            has_refl = False
            if val_node is not None:
                for sub in ast.walk(val_node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        if sub.id not in known_universe:
                            has_refl = True
                        refs.add(state_sym_to_uid.get(sub.id, sub.id))
                    elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in _REFLECTION_NAMES:
                        has_refl = True
            units.append(
                _KernelUnit(
                    unit_id=uid,
                    kind="module_state",
                    start_char=s_c,
                    end_char=e_c,
                    source_text=u_src,
                    defined_symbols=tuple(t_names),
                    referenced_symbols=tuple(sorted(refs - {uid})),
                    mutated_globals=(),
                    has_reflection_or_wildcard=has_refl,
                )
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            uid = node.name
            s_ln = node.lineno - 1
            if getattr(node, "decorator_list", None):
                s_ln = min(d.lineno - 1 for d in node.decorator_list)
            e_ln = getattr(node, "end_lineno", node.lineno)
            s_c = offs[s_ln]
            e_c = offs[e_ln] if e_ln < len(offs) else len(source)
            u_src = "".join(lines[s_ln:e_ln])

            local_vars: Set[str] = set()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in (
                    list(getattr(node.args, "posonlyargs", []))
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                    + ([node.args.vararg] if node.args.vararg else [])
                    + ([node.args.kwarg] if node.args.kwarg else [])
                ):
                    local_vars.add(a.arg)

            explicit_g: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Global, ast.Nonlocal)):
                    explicit_g.update(sub.names)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store) and sub.id not in explicit_g:
                    local_vars.add(sub.id)

            refs = set()
            mut_g: Set[str] = set(explicit_g)
            has_refl = False
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    if sub.func.id in _REFLECTION_NAMES:
                        has_refl = True
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    has_refl = True
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in state_sym_to_uid:
                        mut_g.add(sub.func.value.id)
                if isinstance(sub, ast.Subscript) and isinstance(sub.ctx, ast.Store):
                    if isinstance(sub.value, ast.Name) and sub.value.id in state_sym_to_uid:
                        mut_g.add(sub.value.id)
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    nm = sub.id
                    if nm not in local_vars and nm != uid:
                        if nm in state_sym_to_uid:
                            refs.add(state_sym_to_uid[nm])
                        elif nm in all_known_defs:
                            refs.add(nm)
                        elif nm not in known_universe:
                            has_refl = True

            units.append(
                _KernelUnit(
                    unit_id=uid,
                    kind="function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class",
                    start_char=s_c,
                    end_char=e_c,
                    source_text=u_src,
                    defined_symbols=(uid,),
                    referenced_symbols=tuple(sorted(refs - {uid})),
                    mutated_globals=tuple(sorted(state_sym_to_uid.get(g, g) for g in mut_g)),
                    has_reflection_or_wildcard=has_refl,
                )
            )
        else:
            has_wildcard_or_top_side_effect = True

    units.sort(key=lambda u: u.start_char)
    return units, has_wildcard_or_top_side_effect, all_known_defs | imported_syms


def _kernel_partition_sql(source: str) -> List[_KernelUnit]:
    cte_re = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", re.IGNORECASE)
    units: List[_KernelUnit] = []
    n = len(source)
    with_m = re.search(r"\bWITH\s+(?:RECURSIVE\s+)?", source, re.IGNORECASE)
    is_rec = bool(with_m and "recursive" in with_m.group(0).lower())
    last_end = 0
    cte_names: List[str] = []

    if with_m:
        pos = with_m.end()
        while pos < n:
            m = cte_re.search(source, pos)
            if not m:
                break
            inter = source[pos : m.start()].strip(" ,\n\t")
            if inter and re.match(r"^SELECT\b", inter, re.IGNORECASE):
                break
            cname = m.group(1)
            ustart = m.start()
            op = m.end() - 1
            depth = 0
            idx = op
            in_s = False
            while idx < n:
                ch = source[idx]
                if ch == "'" and (idx == 0 or source[idx - 1] != "\\"):
                    in_s = not in_s
                elif not in_s:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            idx += 1
                            break
                idx += 1
            uend = idx
            usrc = source[ustart:uend]
            has_star = bool(re.search(r"\bSELECT\s+(?:DISTINCT\s+)?(?:\w+\.)?\*", usrc, re.IGNORECASE))
            refs = tuple(c for c in cte_names if re.search(rf"\b{re.escape(c)}\b", usrc, re.IGNORECASE))
            cte_names.append(cname)
            units.append(_KernelUnit(cname, "cte", ustart, uend, usrc, (cname,), refs, (), is_rec or has_star))
            last_end = uend
            pos = uend
            while pos < n and source[pos] in " \t\r\n":
                pos += 1
            if pos < n and source[pos] == ",":
                pos += 1
            else:
                break

    sel_m = re.search(r"\bSELECT\b", source[last_end:], re.IGNORECASE)
    if sel_m:
        fs = last_end + sel_m.start()
        fsrc = source[fs:n]
        has_star = bool(re.search(r"\bSELECT\s+(?:DISTINCT\s+)?(?:\w+\.)?\*", fsrc, re.IGNORECASE))
        refs = tuple(c for c in cte_names if re.search(rf"\b{re.escape(c)}\b", fsrc, re.IGNORECASE))
        units.append(_KernelUnit("final_select", "select", fs, n, fsrc, ("final_select",), refs, (), is_rec or has_star))
    return units


def _kernel_partition_iac(source: str) -> List[_KernelUnit]:
    blk_re = re.compile(
        r'\b(resource|variable|output|data)\s+"([^"]+)"(?:\s+"([^"]+)")?\s*\{',
        re.MULTILINE,
    )
    units: List[_KernelUnit] = []
    pos = 0
    n = len(source)
    known_ids: List[str] = []
    raw_blocks: List[Tuple[str, str, int, int, str]] = []
    while pos < n:
        m = blk_re.search(source, pos)
        if not m:
            break
        bkind, l1, l2 = m.group(1), m.group(2), m.group(3)
        uid = f"{l1}.{l2}" if (bkind == "resource" and l2) else (f"data.{l1}.{l2}" if (bkind == "data" and l2) else f"{bkind}.{l1}")
        bs = m.start()
        op = m.end() - 1
        depth = 0
        idx = op
        in_s = False
        while idx < n:
            ch = source[idx]
            if ch == '"' and (idx == 0 or source[idx - 1] != "\\"):
                in_s = not in_s
            elif not in_s:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        idx += 1
                        break
            idx += 1
        raw_blocks.append((uid, bkind, bs, idx, source[bs:idx]))
        known_ids.append(uid)
        pos = idx

    for uid, bkind, bs, be, bsrc in raw_blocks:
        refs: Set[str] = set()
        for other in known_ids:
            if other == uid:
                continue
            ref_tok = "var." + other.split(".", 1)[1] if other.startswith("variable.") else other
            if ref_tok in bsrc:
                refs.add(other)
        units.append(_KernelUnit(uid, bkind, bs, be, bsrc, (uid,), tuple(sorted(refs)), (), False))
    return units


def _kernel_compute_expected_protected_spans(
    source: str,
    units: List[_KernelUnit],
    authorized_region: Set[str],
) -> List[Dict[str, object]]:
    editable_spans = sorted(
        [(u.start_char, u.end_char) for u in units if u.unit_id in authorized_region],
        key=lambda p: p[0],
    )
    spans: List[Dict[str, object]] = []
    cursor = 0
    for idx, (s, e) in enumerate(editable_spans):
        seg = source[cursor:s].encode("utf-8")
        spans.append(
            {
                "span_index": idx,
                "start_char": cursor,
                "end_char": s,
                "sha256_digest": _sha256_bytes(seg),
                "byte_length": len(seg),
            }
        )
        cursor = e
    tail = source[cursor:].encode("utf-8")
    spans.append(
        {
            "span_index": len(spans),
            "start_char": cursor,
            "end_char": len(source),
            "sha256_digest": _sha256_bytes(tail),
            "byte_length": len(tail),
        }
    )
    return spans


def _verify_pcc_certificate_microkernel(
    orig_source: str,
    edited_source: str,
    cert: Dict[str, object],
    prover_backend: str = "auto",
) -> Tuple[bool, List[str]]:
    """Standalone preservation checker; never an edit authorization or task oracle.

    A True result covers the declared frozen complement only. Use the public
    verifier with independently supplied policy/oracle for task certification.
    """
    reasons: List[str] = []
    if not isinstance(cert, dict) or cert.get("schema_version") != "scopelock.cert.v2.1":
        return False, ["PCC-00: Unsupported certificate schema"]

    if cert.get("original_artifact_digest") != _sha256_bytes(orig_source.encode("utf-8")):
        reasons.append("PCC-01: original_artifact_digest mismatch")
    if cert.get("edited_artifact_digest") != _sha256_bytes(edited_source.encode("utf-8")):
        reasons.append("PCC-02: edited_artifact_digest mismatch")

    domain = str(cert.get("domain", ""))
    if domain not in ("python", "sql", "iac"):
        reasons.append(f"PCC-00: Unsupported or missing domain '{domain}'")
        return False, reasons

    final_status = str(cert.get("final_certification_status", ""))
    if final_status not in ("CERTIFIED_PROVED", "CERTIFIED_TESTED", "CERTIFIED_UNKNOWN", "PRESERVATION_PROVED", "PRESERVATION_TESTED", "PRESERVATION_UNKNOWN", "ABSTAINED"):
        reasons.append(f"PCC-00b: Unacceptable final_certification_status '{final_status}'")
        return False, reasons

    if final_status == "ABSTAINED":
        if orig_source != edited_source:
            reasons.append("PCC-00c: ABSTAINED certificate must preserve original artifact unchanged")
        return len(reasons) == 0, reasons

    final_outcome = final_status.split("_", 1)[1]
    if cert.get("structural_verification_result") != "PROVED" or cert.get("interface_verification_result") != "PROVED" or cert.get("semantic_verification_result") != final_outcome:
        return False, ["PCC-00d: Predicate summaries disagree with the claimed result"]

    # 1. Independently parse both Y_0 and Y' into structural units
    top_hazard = False
    orig_defs_set: Set[str] = set()
    edit_defs_set: Set[str] = set()
    try:
        if domain == "python":
            orig_units, top_h_o, orig_defs_set = _kernel_partition_python(orig_source)
            edit_units, top_h_e, edit_defs_set = _kernel_partition_python(edited_source)
            top_hazard = top_h_o or top_h_e
        elif domain == "sql":
            orig_units = _kernel_partition_sql(orig_source)
            edit_units = _kernel_partition_sql(edited_source)
        else:
            orig_units = _kernel_partition_iac(orig_source)
            edit_units = _kernel_partition_iac(edited_source)
    except Exception as exc:
        reasons.append(f"PCC-02b: Artifact syntax/partition failure in trusted kernel: {exc}")
        return False, reasons

    if not orig_units:
        reasons.append("PCC-02c: Empty unit partition on original artifact")
        return False, reasons

    orig_map = {u.unit_id: u for u in orig_units}
    edit_map = {u.unit_id: u for u in edit_units}
    if len(orig_map) != len(orig_units) or len(edit_map) != len(edit_units):
        return False, ["PCC-02d: Duplicate unit ownership is unsupported"]
    if [u.unit_id for u in orig_units] != [u.unit_id for u in edit_units]:
        return False, ["PCC-02e: Unit addition, deletion or reordering requires an unsupported namespace policy"]

    raw_auth = cert.get("authorized_editable_region")
    if not isinstance(raw_auth, list) or not raw_auth:
        reasons.append("PCC-03a: Missing or empty authorized_editable_region")
        return False, reasons

    auth_set = {str(x) for x in raw_auth}
    if any(type(x) is not str for x in raw_auth) or len(auth_set) != len(raw_auth):
        return False, ["PCC-03a: Malformed or duplicate authorized units"]
    if not auth_set.issubset(set(orig_map.keys())):
        reasons.append(f"PCC-03b: Unknown units in authorized_editable_region: {sorted(auth_set - set(orig_map.keys()))}")
        return False, reasons

    prot_sinks_claimed = set()
    min_ev = cert.get("minimum_cost_evidence")
    if not isinstance(min_ev, dict) or not {"mandatory_seeds", "selected_units", "chosen_strategies", "protected_sinks", "objective_name", "certification_status", "achieved_cost"} <= set(min_ev):
        return False, ["PCC-03f: Incomplete finite-model declaration"]
    if min_ev["selected_units"] != sorted(auth_set) or min_ev["mandatory_seeds"] != cert.get("mandatory_edit_seeds"):
        reasons.append("PCC-03g: Finite-model selected units/seeds mismatch")
    if isinstance(min_ev, dict) and isinstance(min_ev.get("protected_sinks"), list):
        prot_sinks_claimed = {str(x) for x in min_ev["protected_sinks"]}
    if prot_sinks_claimed & auth_set:
        reasons.append(f"PCC-03c: Authorized editable region violates protected_sinks {sorted(prot_sinks_claimed & auth_set)}")

    frozen_set = set(orig_map.keys()) - auth_set
    # Exact reconstruction prevents inserting text between protected segments or
    # hiding declarations inside a permissive gap search.
    parts: List[str] = []
    original_cursor = 0
    for unit in orig_units:
        if unit.unit_id in auth_set:
            parts.append(orig_source[original_cursor:unit.start_char])
            parts.append(edit_map[unit.unit_id].source_text)
            original_cursor = unit.end_char
    parts.append(orig_source[original_cursor:])
    if "".join(parts) != edited_source:
        reasons.append("PCC-04f: Edited text is not an exact replacement of authorized unit spans")

    # 2. Independently recompute 100% of protected source spans and reject hash-only or incomplete certificates!
    expected_spans = _kernel_compute_expected_protected_spans(orig_source, orig_units, auth_set)
    claimed_spans = cert.get("protected_source_spans")
    if not isinstance(claimed_spans, list) or len(claimed_spans) != len(expected_spans):
        reasons.append(
            f"PCC-03: Incomplete protected_source_spans coverage (expected {len(expected_spans)} spans, got "
            f"{len(claimed_spans) if isinstance(claimed_spans, list) else 'non-list'})"
        )
        return False, reasons

    for exp_sp, clm_sp in zip(expected_spans, claimed_spans):
        if not isinstance(clm_sp, dict):
            reasons.append("PCC-03d: Malformed protected_source_span entry")
            return False, reasons
        for k in ("span_index", "start_char", "end_char", "sha256_digest", "byte_length"):
            if clm_sp.get(k) != exp_sp[k]:
                reasons.append(f"PCC-03e: Protected span {exp_sp['span_index']} mismatch on field '{k}'")
                break

    # Verify exact prefix, suffix, ordered frozen spans, AND exact frozen unit byte preservation without injected units
    p0_txt = orig_source[int(expected_spans[0]["start_char"]) : int(expected_spans[0]["end_char"])]
    pm_txt = orig_source[int(expected_spans[-1]["start_char"]) : int(expected_spans[-1]["end_char"])]
    if p0_txt and not edited_source.startswith(p0_txt):
        reasons.append("PCC-04a: Edited artifact prefix tampered outside first editable hole")
    if pm_txt and not edited_source.endswith(pm_txt):
        reasons.append("PCC-04b: Edited artifact suffix tampered outside last editable hole")

    cursor = 0
    for exp_sp in expected_spans:
        seg = orig_source[int(exp_sp["start_char"]) : int(exp_sp["end_char"])]
        if not seg:
            continue
        pos = edited_source.find(seg, cursor)
        if pos == -1:
            reasons.append(f"PCC-04: Frozen span [{exp_sp['start_char']},{exp_sp['end_char']}) missing or mutated in Y'")
        else:
            cursor = pos + len(seg)

    for f_uid in sorted(frozen_set):
        if f_uid not in edit_map:
            reasons.append(f"PCC-04c: Frozen unit '{f_uid}' deleted in Y'")
        elif edit_map[f_uid].source_text != orig_map[f_uid].source_text:
            reasons.append(f"PCC-04d: Frozen unit '{f_uid}' mutated in Y'")

    # Check if newly introduced top-level symbols in Y' shadow any symbol referenced inside frozen units F
    newly_added_defs = edit_defs_set - orig_defs_set
    shadowed_frozen_units: Set[str] = set()
    if domain == "python" and newly_added_defs:
        for f_uid in frozen_set:
            if f_uid in edit_map:
                f_ast = ast.parse(edit_map[f_uid].source_text)
                used_names = {n.id for n in ast.walk(f_ast) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
                if used_names & newly_added_defs:
                    shadowed_frozen_units.add(f_uid)

    # 3. Independently verify Level-2 interface preservation across frozen units and interface-locked producers
    if domain == "python":
        tree_o = ast.parse(orig_source)
        tree_e = ast.parse(edited_source)
        for tree in (tree_o, tree_e):
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in auth_set:
                    if any(isinstance(n, (ast.Attribute, ast.Subscript, ast.Global, ast.Nonlocal,
                                          ast.Delete, ast.Import, ast.ImportFrom, ast.Yield, ast.YieldFrom,
                                          ast.Await, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                          ast.GeneratorExp)) for n in ast.walk(node)):
                        top_hazard = True
                    if isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)) or node.decorator_list:
                        top_hazard = True
        ctx_o = _build_module_context(tree_o)
        ctx_e = _build_module_context(tree_e)
        if ctx_o.has_unmodeled_toplevel_exec or ctx_e.has_unmodeled_toplevel_exec:
            top_hazard = True
        fn_o_by_name = {n.name: n for n in tree_o.body if isinstance(n, ast.FunctionDef)}
        fn_e_by_name = {n.name: n for n in tree_e.body if isinstance(n, ast.FunctionDef)}
        chosen_strats = dict(min_ev.get("chosen_strategies", {})) if isinstance(min_ev, dict) else {}
        for uid, st_name in chosen_strats.items():
            if st_name in ("preserve_interface", "compatible_adapter"):
                if uid in fn_o_by_name and uid in fn_e_by_name:
                    if_errs = verify_full_interface_compatibility(fn_o_by_name[uid], fn_e_by_name[uid])
                    for ie in if_errs:
                        reasons.append(f"PCC-04e: Level-2 interface compatibility violation: {ie}")

    # 4. Independently compute complete dependency graph, cut edges (R -> F), and per-unit semantic obligation bounds
    # Directed edge `prod -> cons` means `cons` references `prod` (or `prod` mutates shared global read/written by `cons`)
    outgoing: Dict[str, Set[str]] = {u.unit_id: set() for u in orig_units}
    incoming: Dict[str, Set[str]] = {u.unit_id: set() for u in orig_units}
    shared_state_tainted: Set[str] = set()

    global_readers: Dict[str, Set[str]] = {}
    for u in orig_units:
        for r_sym in u.referenced_symbols:
            if r_sym in orig_map:
                outgoing[r_sym].add(u.unit_id)
                incoming[u.unit_id].add(r_sym)
            if r_sym.startswith("state:"):
                global_readers.setdefault(r_sym, set()).add(u.unit_id)
        for m_glob in u.mutated_globals:
            global_readers.setdefault(m_glob, set()).add(u.unit_id)

    for u in orig_units:
        if u.unit_id in auth_set:
            for m_glob in u.mutated_globals:
                for reader in global_readers.get(m_glob, set()):
                    if reader != u.unit_id:
                        outgoing[u.unit_id].add(reader)
                        incoming[reader].add(u.unit_id)
                        shared_state_tainted.add(reader)
    # Also inspect edited units in R for newly introduced global mutations!
    for u_e in edit_units:
        if u_e.unit_id in auth_set and u_e.mutated_globals:
            for m_glob in u_e.mutated_globals:
                for reader in global_readers.get(m_glob, set()):
                    if reader in frozen_set:
                        shared_state_tainted.add(reader)

    # Transitive reachability from R and from reflection/unknown hazards
    reach_from_R = set(auth_set)
    q = list(auth_set)
    while q:
        cur = q.pop(0)
        for nxt in outgoing.get(cur, set()):
            if nxt not in reach_from_R:
                reach_from_R.add(nxt)
                q.append(nxt)

    hazard_seeds = {u.unit_id for u in orig_units if u.has_reflection_or_wildcard} | {
        u.unit_id for u in edit_units if u.unit_id in auth_set and u.has_reflection_or_wildcard
    }
    reach_from_hazard = set(hazard_seeds)
    qh = list(hazard_seeds)
    while qh:
        cur = qh.pop(0)
        for nxt in outgoing.get(cur, set()):
            if nxt not in reach_from_hazard:
                reach_from_hazard.add(nxt)
                qh.append(nxt)

    # Active direct cut edges: `(u in R, v in F)` where `v` directly depends on `u`
    required_cut_edges: Set[Tuple[str, str]] = {
        (u_id, v_id)
        for u_id in auth_set
        for v_id in outgoing.get(u_id, set())
        if v_id in frozen_set
    }

    # Check complete `per_unit_semantic_outcomes` coverage in certificate
    claimed_unit_outcomes = cert.get("per_unit_semantic_outcomes")
    if not isinstance(claimed_unit_outcomes, dict) or set(claimed_unit_outcomes.keys()) != frozen_set:
        reasons.append(
            f"PCC-05a: Incomplete per_unit_semantic_outcomes coverage (expected {sorted(frozen_set)}, "
            f"got {sorted(claimed_unit_outcomes.keys()) if isinstance(claimed_unit_outcomes, dict) else 'invalid'})"
        )
        return False, reasons

    raw_rvcs = cert.get("cut_edge_rvc_obligations")
    if not isinstance(raw_rvcs, list):
        reasons.append("PCC-05b: Missing cut_edge_rvc_obligations list")
        return False, reasons

    rvc_by_edge: Dict[Tuple[str, str], Dict[str, object]] = {}
    for item in raw_rvcs:
        if isinstance(item, dict):
            edge_k = (str(item.get("producer_unit", "")), str(item.get("consumer_unit", "")))
            if edge_k in rvc_by_edge:
                reasons.append("PCC-05b: Duplicate cut obligation")
            rvc_by_edge[edge_k] = item
        else:
            reasons.append("PCC-05b: Malformed cut obligation")

    # If ANY cut edge is claimed PROVED (or final certificate claims CERTIFIED_PROVED), ALL required cut edges must be covered!
    missing_cut_obligations = required_cut_edges - set(rvc_by_edge.keys())
    if missing_cut_obligations:
        reasons.append(f"PCC-05c: Missing cut-edge RVC obligations for boundary edges {sorted(missing_cut_obligations)}")
    if set(rvc_by_edge) - required_cut_edges:
        reasons.append("PCC-05c: Extraneous cut-edge obligation")

    # 5. Construct and discharge VCs INSIDE the trusted verifier (ZERO trust in generator SMT!)
    trusted_edge_status: Dict[Tuple[str, str], str] = {}
    for u_prod, v_cons in sorted(required_cut_edges):
        claimed_ob = rvc_by_edge.get((u_prod, v_cons))
        if claimed_ob is not None and str(claimed_ob.get("status", "")) == "VIOLATED":
            reasons.append(f"PCC-05d: Cut edge ({u_prod}->{v_cons}) carries VIOLATED status")
            trusted_edge_status[(u_prod, v_cons)] = "VIOLATED"
            continue

        if domain == "python":
            vc_res = compile_and_prove_trusted_python_cut_vc(
                orig_module_source=orig_source,
                edit_module_source=edited_source,
                producer_unit=u_prod,
                consumer_unit=v_cons,
                prover_backend=prover_backend,
            )
            trusted_edge_status[(u_prod, v_cons)] = vc_res.status
            if vc_res.status == "VIOLATED" and (
                vc_res.proof_engine == "call_binding_type_error"
                or final_outcome == "PROVED"
                or v_cons in prot_sinks_claimed
                or (claimed_ob is not None and str(claimed_ob.get("status", "")) == "PROVED")
            ):
                reasons.append(
                    f"PCC-06: Trusted kernel refuted cut edge ({u_prod}->{v_cons}): {vc_res.proof_engine} {vc_res.reason_or_witness}"
                )
            elif claimed_ob is not None and str(claimed_ob.get("status", "")) == "PROVED":
                if vc_res.status != "PROVED":
                    reasons.append(
                        f"PCC-07: Certificate claims PROVED on ({u_prod}->{v_cons}), but trusted VC kernel returned {vc_res.status} ({vc_res.proof_engine})"
                    )
                else:
                    # Also verify that certificate's recorded SMT-LIB2 script was NOT tampered/forged!
                    cert_smt = str(claimed_ob.get("smtlib2_script", "")).strip()
                    if cert_smt != vc_res.smtlib2_v26_script.strip():
                        reasons.append(
                            f"PCC-07b: Certificate SMT-LIB2 script on ({u_prod}->{v_cons}) diverges from trusted kernel VC"
                        )
        else:
            # SQL / IaC connected cut edges are validated via differential/schema checks (TESTED/UNKNOWN, never PROVED)
            trusted_edge_status[(u_prod, v_cons)] = "TESTED"
            if claimed_ob is not None and str(claimed_ob.get("status", "")) == "PROVED":
                reasons.append(f"PCC-07c: Unsupported PROVED cut-edge claim in domain '{domain}' on ({u_prod}->{v_cons})")

    # 6. Verify every frozen unit's claimed semantic outcome does not exceed the trusted kernel's sound upper bound
    def _ancestors_in_orig(uid: str) -> Set[str]:
        vis = {uid}
        st = [uid]
        while st:
            c = st.pop()
            for p in incoming.get(c, set()):
                if p not in vis:
                    vis.add(p)
                    st.append(p)
        return vis

    rank = {"VIOLATED": 0, "UNKNOWN": 1, "TESTED": 2, "PROVED": 3}
    all_frozen_proved = True

    for f_uid in sorted(frozen_set):
        claimed_u_st = str(claimed_unit_outcomes.get(f_uid, "VIOLATED"))
        if claimed_u_st not in ("PROVED", "TESTED", "UNKNOWN"):
            reasons.append(f"PCC-08a: Invalid semantic status '{claimed_u_st}' on frozen unit '{f_uid}'")
            all_frozen_proved = False
            continue

        anc = _ancestors_in_orig(f_uid)
        edited_anc = anc & auth_set
        has_hazard = (
            top_hazard
            or (f_uid in reach_from_hazard)
            or (f_uid in shared_state_tainted)
            or bool(anc & shared_state_tainted)
            or (f_uid in shadowed_frozen_units)
            or bool(anc & shadowed_frozen_units)
        )

        if has_hazard:
            max_allowed = "UNKNOWN"
        elif not edited_anc:
            max_allowed = "PROVED"
        else:
            # Every edge crossing from `edited_anc` into `(anc \ auth_set)` MUST be PROVED by trusted VC!
            entering_cut_edges = [
                (u_p, v_c)
                for u_p in edited_anc
                for v_c in outgoing.get(u_p, set())
                if v_c in (anc - auth_set)
            ]
            if (
                domain == "python"
                and entering_cut_edges
                and all(trusted_edge_status.get(ce) == "PROVED" for ce in entering_cut_edges)
                and all(orig_map[u_p].kind == "function" for u_p in edited_anc)
            ):
                max_allowed = "PROVED"
            else:
                max_allowed = "TESTED"

        if rank[claimed_u_st] > rank[max_allowed]:
            reasons.append(
                f"PCC-08: Unsound semantic claim on frozen unit '{f_uid}': claimed '{claimed_u_st}', "
                f"trusted upper bound is '{max_allowed}'"
            )
        if claimed_u_st != "PROVED" or max_allowed != "PROVED":
            all_frozen_proved = False

    if final_outcome == "PROVED" and not all_frozen_proved:
        reasons.append("PCC-09: Certificate claims CERTIFIED_PROVED without complete trusted PROVED coverage over F")
    if any(rank.get(str(value), -1) < rank[final_outcome] for value in claimed_unit_outcomes.values()):
        reasons.append("PCC-09b: Aggregate preservation result exceeds a per-unit outcome")

    return (len(reasons) == 0), reasons


def verify_pcc_certificate_microkernel(orig_source, edited_source, cert, prover_backend="auto"):
    """Fail-closed preservation-only entry point; not a task/optimality decision.

    The declared region is a premise here. Only IndependentCertificateVerifier
    binds it to external authority and recomputes optimization and task success.
    """
    try:
        import json
        snapshot = json.loads(json.dumps(cert, allow_nan=False))
        return _verify_pcc_certificate_microkernel(orig_source, edited_source, snapshot, prover_backend)
    except Exception as exc:
        return False, [f"PCC-00: Malformed or unsupported certificate: {type(exc).__name__}: {exc}"]
