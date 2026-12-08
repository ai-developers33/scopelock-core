"""Restricted Python verification-condition compiler shared by PCC and RVC.

PROVED is relative to the returned proved_scope and the correctness of this
translator, its algebraic rewrites, and the selected solver. A fresh solver
rerun checks the generated formula; it does not independently validate the
Python-to-formula translation. Unsupported binding, input-domain and module
definition semantics return UNKNOWN.
"""

from __future__ import annotations
import ast
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


class UnsupportedPythonConstruct(Exception):
    """Raised when syntax or runtime-domain evidence is outside the supported fragment."""


class CallBindingTypeError(Exception):
    """Raised whenever a concrete Python call site definitely raises `TypeError` on signature binding."""


@dataclass(frozen=True)
class CallSiteProjection:
    """Exact syntactic call-site shape `u(a_1..a_p, k_1=w_1..k_m=w_m)` observed inside consumer `v`."""
    num_positional: int
    keyword_names: Tuple[str, ...]

    def canonical_id(self) -> str:
        kws = ",".join(self.keyword_names)
        return f"pos={self.num_positional};kw=[{kws}]"


@dataclass(frozen=True)
class SymExpr:
    """Total denotational representation of an expression: value term, exception condition term, and sort."""
    val: str       # SMT-LIB2 term of sort `sort` ('Int' | 'Bool')
    err: str       # SMT-LIB2 Bool term: exact condition under which evaluating expression raises ZeroDivisionError
    sort: str      # 'Int' | 'Bool'


@dataclass(frozen=True)
class TrustedCutVCResult:
    """Trusted VC compilation and discharge result for a cut edge `(producer -> consumer)`."""
    producer_unit: str
    consumer_unit: str
    call_projections: Tuple[str, ...]
    status: str                  # 'PROVED' | 'VIOLATED' | 'UNKNOWN'
    proof_engine: str            # 'z3_smt_unsat' | 'symbolic_total_normalizer' | 'call_binding_type_error' | ...
    smtlib2_v26_script: str      # Trusted verifier-constructed SMT-LIB2 script (empty if UNKNOWN/binding error)
    orig_summary: str
    edit_summary: str
    reason_or_witness: Optional[Dict[str, object]] = None
    proved_scope: Optional[str] = None


def _smt_or(a: str, b: str) -> str:
    if a == "false":
        return b
    if b == "false":
        return a
    if a == "true" or b == "true":
        return "true"
    if a == b:
        return a
    return f"(or {a} {b})"


def _smt_and(a: str, b: str) -> str:
    if a == "false" or b == "false":
        return "false"
    if a == "true":
        return b
    if b == "true":
        return a
    if a == b:
        return a
    return f"(and {a} {b})"


def _smt_not(a: str) -> str:
    if a == "true":
        return "false"
    if a == "false":
        return "true"
    return f"(not {a})"


def _smt_ite(cond: str, t_br: str, f_br: str) -> str:
    if cond == "true":
        return t_br
    if cond == "false":
        return f_br
    if t_br == f_br:
        return t_br
    return f"(ite {cond} {t_br} {f_br})"


def _is_safe_type_annotation(ann: Optional[ast.AST]) -> bool:
    """Conservative definition-time whitelist, not an arbitrary annotation AST walk.

    Subscripts/attributes/unions may raise or execute user code. Only builtin
    Int/Bool names and inert literal annotations are supported for proof.
    """
    if ann is None:
        return True
    return ((isinstance(ann, ast.Name) and ann.id in {"int", "bool"}) or
            (isinstance(ann, ast.Constant) and type(ann.value) in (str, int, bool, type(None))))


def _literal_default(node: ast.AST) -> bool:
    """Defaults requiring name lookup/calls need definition-time environments."""
    return ((isinstance(node, ast.Constant) and type(node.value) in (int, bool)) or
            (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub))
             and isinstance(node.operand, ast.Constant) and type(node.operand.value) is int))


def _safe_literal_defaults(fn: ast.FunctionDef) -> bool:
    return all(_literal_default(node) for node in list(fn.args.defaults) +
               [node for node in fn.args.kw_defaults if node is not None])


def _lexical_local_names(fn: ast.FunctionDef) -> Set[str]:
    """Python binding scope is lexical, including assignments after a return."""
    names = {arg.arg for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
    if fn.args.vararg: names.add(fn.args.vararg.arg)
    if fn.args.kwarg: names.add(fn.args.kwarg.arg)
    class Bindings(ast.NodeVisitor):
        def visit_Name(self, node):
            if isinstance(node.ctx, (ast.Store, ast.Del)): names.add(node.id)
        def visit_FunctionDef(self, node): names.add(node.name)
        def visit_AsyncFunctionDef(self, node): names.add(node.name)
        def visit_ClassDef(self, node): names.add(node.name)
        def visit_Import(self, node):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        def visit_ImportFrom(self, node):
            names.update(alias.asname or alias.name for alias in node.names)
        def visit_ExceptHandler(self, node):
            if node.name: names.add(node.name)
            self.generic_visit(node)
        def visit_MatchAs(self, node):
            if node.name: names.add(node.name)
            self.generic_visit(node)
        def visit_MatchStar(self, node):
            if node.name: names.add(node.name)
        def visit_MatchMapping(self, node):
            if node.rest: names.add(node.rest)
            self.generic_visit(node)
    visitor = Bindings()
    for statement in fn.body: visitor.visit(statement)
    return names


def _function_has_safe_annotations(fn: ast.FunctionDef) -> bool:
    all_arg_nodes = (
        list(getattr(fn.args, "posonlyargs", []))
        + list(fn.args.args)
        + list(fn.args.kwonlyargs)
        + ([fn.args.vararg] if fn.args.vararg else [])
        + ([fn.args.kwarg] if fn.args.kwarg else [])
    )
    for a in all_arg_nodes:
        if not _is_safe_type_annotation(a.annotation):
            return False
    return _is_safe_type_annotation(fn.returns)



@dataclass
class _ModuleContext:
    functions: Dict[str, ast.FunctionDef]
    duplicate_or_unsupported_defs: Set[str]
    global_consts: Dict[str, SymExpr]
    global_def_err: str
    mutated_globals: Set[str]
    has_unmodeled_toplevel_exec: bool = False


def _build_module_context(tree: ast.Module) -> _ModuleContext:
    """Index top-level functions and immutable constant globals while flagging shadowing/side-effects."""
    fns: Dict[str, ast.FunctionDef] = {}
    bad_defs: Set[str] = set()
    seen_names: Set[str] = set()
    g_consts: Dict[str, SymExpr] = {}
    mutated_globals: Set[str] = set()
    g_err = "false"
    unmodeled_top = False

    for sub in ast.walk(tree):
        if isinstance(sub, ast.Global):
            mutated_globals.update(sub.names)

    for idx, node in enumerate(tree.body):
        if isinstance(node, ast.FunctionDef):
            definition_supported = not node.decorator_list and _function_has_safe_annotations(node) and _safe_literal_defaults(node)
            if not definition_supported:
                # Unsupported definition-time evaluation can prevent the entire
                # module loading, even if this function is never called.
                unmodeled_top = True
            if node.name in seen_names or not definition_supported:
                bad_defs.add(node.name)
            else:
                has_yield = any(isinstance(s, (ast.Yield, ast.YieldFrom)) for s in ast.walk(node))
                if has_yield:
                    bad_defs.add(node.name)
                else:
                    fns[node.name] = node
            seen_names.add(node.name)
        elif isinstance(node, (ast.AsyncFunctionDef, ast.ClassDef)):
            unmodeled_top = True
            bad_defs.add(node.name)
            seen_names.add(node.name)
        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                nm = node.targets[0].id
                if nm in seen_names or nm in mutated_globals:
                    bad_defs.add(nm)
                    g_consts.pop(nm, None)
                    unmodeled_top = True
                else:
                    try:
                        cexpr = _compile_expr(
                            node.value,
                            local_env={},
                            mod_ctx=_ModuleContext({}, set(), dict(g_consts), "false", mutated_globals),
                            call_stack=frozenset(),
                        )
                        g_err = _smt_or(g_err, cexpr.err)
                        if cexpr.err == "false":
                            g_consts[nm] = cexpr
                        else:
                            bad_defs.add(nm)
                    except UnsupportedPythonConstruct:
                        # Even a bare unknown Name can raise during module loading.
                        # Untranslated top-level expressions are never assumed inert.
                        unmodeled_top = True
                        bad_defs.add(nm)
                seen_names.add(nm)
            else:
                unmodeled_top = True
                for t in node.targets:
                    for n_sub in ast.walk(t):
                        if isinstance(n_sub, ast.Name):
                            bad_defs.add(n_sub.id)
                            seen_names.add(n_sub.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            nm = node.target.id
            if not _is_safe_type_annotation(node.annotation):
                unmodeled_top = True
                bad_defs.add(nm)
            elif nm in seen_names or nm in mutated_globals or node.value is None:
                bad_defs.add(nm)
                g_consts.pop(nm, None)
            else:
                try:
                    cexpr = _compile_expr(
                        node.value,
                        local_env={},
                        mod_ctx=_ModuleContext({}, set(), dict(g_consts), "false", mutated_globals),
                        call_stack=frozenset(),
                    )
                    g_err = _smt_or(g_err, cexpr.err)
                    if cexpr.err == "false":
                        g_consts[nm] = cexpr
                    else:
                        bad_defs.add(nm)
                except UnsupportedPythonConstruct:
                    unmodeled_top = True
                    bad_defs.add(nm)
            seen_names.add(nm)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            unmodeled_top = True  # Import execution is outside the pure proof fragment.
            for alias in node.names:
                if alias.name == "*":
                    unmodeled_top = True
                nm = (alias.asname or alias.name).split(".")[0]
                bad_defs.add(nm)
                seen_names.add(nm)
        elif idx == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        elif isinstance(node, ast.Pass):
            continue
        elif isinstance(node, ast.Expr):
            try:
                e_top = _compile_expr(
                    node.value,
                    local_env={},
                    mod_ctx=_ModuleContext({}, set(), dict(g_consts), "false", mutated_globals),
                    call_stack=frozenset(),
                )
                g_err = _smt_or(g_err, e_top.err)
            except UnsupportedPythonConstruct:
                unmodeled_top = True
        else:
            unmodeled_top = True
            for n_sub in ast.walk(node):
                if isinstance(n_sub, ast.Name) and isinstance(n_sub.ctx, ast.Store):
                    bad_defs.add(n_sub.id)

    for nm in bad_defs:
        fns.pop(nm, None)
        g_consts.pop(nm, None)

    return _ModuleContext(
        functions=fns,
        duplicate_or_unsupported_defs=bad_defs,
        global_consts=g_consts,
        global_def_err=g_err,
        mutated_globals=mutated_globals,
        has_unmodeled_toplevel_exec=unmodeled_top,
    )


def extract_consumer_call_projections(
    consumer_fn_or_stmt_source: str,
    producer_name: str,
) -> Tuple[str, List[CallSiteProjection]]:
    """Inspect how frozen consumer `v` references `producer_name`."""
    tree = ast.parse(consumer_fn_or_stmt_source)
    direct_call_func_nodes: Set[int] = set()
    projections: Set[CallSiteProjection] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == producer_name and isinstance(node.ctx, (ast.Store, ast.Del)):
            return "DYNAMIC_OR_ALIASED", []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == producer_name:
            direct_call_func_nodes.add(id(node.func))
            if any(isinstance(a, ast.Starred) for a in node.args):
                return "DYNAMIC_OR_ALIASED", []
            if any(kw.arg is None for kw in node.keywords):
                return "DYNAMIC_OR_ALIASED", []
            kw_names = tuple(str(kw.arg) for kw in node.keywords)
            projections.add(CallSiteProjection(num_positional=len(node.args), keyword_names=kw_names))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == producer_name and isinstance(node.ctx, ast.Load):
            if id(node) not in direct_call_func_nodes:
                return "DYNAMIC_OR_ALIASED", []

    if not projections:
        return "NONE", []
    return "OK", sorted(projections, key=lambda p: (p.num_positional, p.keyword_names))


def check_static_call_compatibility(
    fn_node: ast.FunctionDef,
    proj: CallSiteProjection,
) -> Tuple[str, str]:
    """Faithful PEP 570 / PEP 3102 static call-binding check."""
    posonly = [a.arg for a in getattr(fn_node.args, "posonlyargs", [])]
    reg_args = [a.arg for a in fn_node.args.args]
    pos_slots = posonly + reg_args
    n_pos = len(pos_slots)
    n_pos_def = len(fn_node.args.defaults)
    def_start = n_pos - n_pos_def
    kwonly = [a.arg for a in fn_node.args.kwonlyargs]
    kw_defaults = fn_node.args.kw_defaults
    has_vararg = fn_node.args.vararg is not None
    has_kwarg = fn_node.args.kwarg is not None

    if proj.num_positional > n_pos and not has_vararg:
        return "VIOLATED", f"TypeError: {fn_node.name}() takes at most {n_pos} positional arguments ({proj.num_positional} given)"

    bound_pos_indices: Set[int] = set(range(min(proj.num_positional, n_pos)))
    bound_kwonly: Set[str] = set()

    for kw in proj.keyword_names:
        if kw in reg_args:
            slot_idx = len(posonly) + reg_args.index(kw)
            if slot_idx in bound_pos_indices:
                return "VIOLATED", f"TypeError: {fn_node.name}() got multiple values for argument '{kw}'"
            bound_pos_indices.add(slot_idx)
        elif kw in kwonly:
            if kw in bound_kwonly:
                return "VIOLATED", f"TypeError: {fn_node.name}() got repeated keyword argument '{kw}'"
            bound_kwonly.add(kw)
        elif kw in posonly:
            if not has_kwarg:
                return "VIOLATED", f"TypeError: {fn_node.name}() positional-only argument '{kw}' passed as keyword"
        else:
            if not has_kwarg:
                return "VIOLATED", f"TypeError: {fn_node.name}() got an unexpected keyword argument '{kw}'"

    for slot_idx in range(n_pos):
        if slot_idx not in bound_pos_indices and slot_idx < def_start:
            return "VIOLATED", f"TypeError: {fn_node.name}() missing required positional argument '{pos_slots[slot_idx]}'"

    for kw_i, kw_nm in enumerate(kwonly):
        if kw_nm not in bound_kwonly and kw_defaults[kw_i] is None:
            return "VIOLATED", f"TypeError: {fn_node.name}() missing required keyword-only argument '{kw_nm}'"

    if has_vararg or has_kwarg:
        return "UNKNOWN", f"{fn_node.name}() uses variadic *args/**kwargs"
    return "OK", ""


def verify_full_interface_compatibility(orig_fn: ast.FunctionDef, edit_fn: ast.FunctionDef) -> List[str]:
    """Verify Level-2 Python signature compatibility (arity, keyword parameter names, posonly, and kwonly)."""
    violations: List[str] = []
    o_posonly = [a.arg for a in getattr(orig_fn.args, "posonlyargs", [])]
    o_reg = [a.arg for a in orig_fn.args.args]
    o_pos = o_posonly + o_reg
    o_min = len(o_pos) - len(orig_fn.args.defaults)
    o_max = len(o_pos)

    e_posonly = [a.arg for a in getattr(edit_fn.args, "posonlyargs", [])]
    e_reg = [a.arg for a in edit_fn.args.args]
    e_pos = e_posonly + e_reg
    e_min = len(e_pos) - len(edit_fn.args.defaults)
    e_max = len(e_pos)
    has_e_vararg = edit_fn.args.vararg is not None
    has_e_kwarg = edit_fn.args.kwarg is not None

    if e_min > o_min:
        violations.append(
            f"Required positional arity increased on '{orig_fn.name}': {o_min} -> {e_min}"
        )
    if not has_e_vararg and e_max < o_max:
        violations.append(
            f"Maximum positional arity decreased on '{orig_fn.name}': {o_max} -> {e_max}"
        )

    # Every original keyword-callable parameter name (`o_reg` and `orig.kwonlyargs`) must remain keyword-callable!
    e_kw_callable = set(e_reg) | {a.arg for a in edit_fn.args.kwonlyargs}
    if not has_e_kwarg:
        for k_orig in o_reg + [a.arg for a in orig_fn.args.kwonlyargs]:
            if k_orig not in e_kw_callable:
                violations.append(
                    f"Keyword-callable parameter '{k_orig}' on '{orig_fn.name}' was renamed, removed, or made positional-only"
                )

    # Check that positional slot index of any kept regular parameter did not shift incompatibly
    for idx, p_nm in enumerate(o_reg):
        orig_slot = len(o_posonly) + idx
        if p_nm in e_reg:
            edit_slot = len(e_posonly) + e_reg.index(p_nm)
            if edit_slot != orig_slot:
                violations.append(
                    f"Parameter '{p_nm}' on '{orig_fn.name}' shifted positional slot {orig_slot} -> {edit_slot}"
                )

    # Check newly introduced REQUIRED keyword-only parameters (`kw_defaults[i] is None`)!
    o_req_kwonly = {
        kw.arg for kw, d in zip(orig_fn.args.kwonlyargs, orig_fn.args.kw_defaults) if d is None
    }
    e_req_kwonly = {
        kw.arg for kw, d in zip(edit_fn.args.kwonlyargs, edit_fn.args.kw_defaults) if d is None
    }
    newly_req_kwonly = sorted(e_req_kwonly - o_req_kwonly)
    if newly_req_kwonly:
        violations.append(
            f"Newly introduced required keyword-only parameter(s) on '{orig_fn.name}': {newly_req_kwonly}"
        )

    return violations


def _bind_and_compile_function_call(
    fn_node: ast.FunctionDef,
    pos_arg_exprs: Sequence[SymExpr],
    kw_arg_exprs: Dict[str, SymExpr],
    mod_ctx: _ModuleContext,
    call_stack: FrozenSet[str],
) -> SymExpr:
    """Bind arguments to `fn_node` following exact Python semantics and compile its body to a total `SymExpr`."""
    if mod_ctx.has_unmodeled_toplevel_exec:
        raise UnsupportedPythonConstruct("Module contains unmodeled top-level executable statements")
    if fn_node.name in call_stack or len(call_stack) >= 6:
        raise UnsupportedPythonConstruct(f"Recursive or deep call chain involving '{fn_node.name}'")

    proj = CallSiteProjection(num_positional=len(pos_arg_exprs), keyword_names=tuple(kw_arg_exprs.keys()))
    b_status, b_reason = check_static_call_compatibility(fn_node, proj)
    if b_status == "VIOLATED":
        raise CallBindingTypeError(b_reason)
    if b_status != "OK":
        raise UnsupportedPythonConstruct(b_reason)

    posonly = [a.arg for a in getattr(fn_node.args, "posonlyargs", [])]
    reg_args = [a.arg for a in fn_node.args.args]
    pos_slots = posonly + reg_args
    n_pos = len(pos_slots)
    n_pos_def = len(fn_node.args.defaults)
    def_start = n_pos - n_pos_def

    compiled_pos_defaults: Dict[int, SymExpr] = {}
    def_time_err = mod_ctx.global_def_err
    for d_idx, d_ast in enumerate(fn_node.args.defaults):
        if isinstance(d_ast, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
            raise UnsupportedPythonConstruct("Mutable default argument")
        c_def = _compile_expr(d_ast, local_env={}, mod_ctx=mod_ctx, call_stack=call_stack | {fn_node.name})
        def_time_err = _smt_or(def_time_err, c_def.err)
        compiled_pos_defaults[def_start + d_idx] = c_def

    kwonly = [a.arg for a in fn_node.args.kwonlyargs]
    compiled_kw_defaults: Dict[str, SymExpr] = {}
    for k_idx, k_nm in enumerate(kwonly):
        kd_ast = fn_node.args.kw_defaults[k_idx]
        if kd_ast is not None:
            if isinstance(kd_ast, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
                raise UnsupportedPythonConstruct("Mutable kwonly default argument")
            c_kdef = _compile_expr(kd_ast, local_env={}, mod_ctx=mod_ctx, call_stack=call_stack | {fn_node.name})
            def_time_err = _smt_or(def_time_err, c_kdef.err)
            compiled_kw_defaults[k_nm] = c_kdef

    call_err = def_time_err
    for pe in pos_arg_exprs:
        call_err = _smt_or(call_err, pe.err)
    for k_nm in proj.keyword_names:
        call_err = _smt_or(call_err, kw_arg_exprs[k_nm].err)

    callee_env: Dict[str, SymExpr] = {}
    # None marks a lexically local but not yet definitely assigned variable.
    # Such a read is UNKNOWN rather than incorrectly falling back to globals.
    for local_name in _lexical_local_names(fn_node):
        callee_env[local_name] = None  # type: ignore[assignment]
    for i, pe in enumerate(pos_arg_exprs):
        callee_env[pos_slots[i]] = SymExpr(val=pe.val, err="false", sort=pe.sort)
    for k_nm, ke in kw_arg_exprs.items():
        callee_env[k_nm] = SymExpr(val=ke.val, err="false", sort=ke.sort)
    for slot_idx in range(n_pos):
        p_nm = pos_slots[slot_idx]
        if callee_env.get(p_nm) is None:
            d_sym = compiled_pos_defaults[slot_idx]
            callee_env[p_nm] = SymExpr(val=d_sym.val, err="false", sort=d_sym.sort)
    for k_nm in kwonly:
        if callee_env.get(k_nm) is None:
            kd_sym = compiled_kw_defaults[k_nm]
            callee_env[k_nm] = SymExpr(val=kd_sym.val, err="false", sort=kd_sym.sort)

    for sub in ast.walk(fn_node):
        if isinstance(sub, (ast.Global, ast.Nonlocal)):
            raise UnsupportedPythonConstruct("global/nonlocal declaration inside function")

    return _compile_stmt_list(
        stmts=fn_node.body,
        local_env=callee_env,
        path_guard="true",
        acc_err=call_err,
        mod_ctx=mod_ctx,
        call_stack=call_stack | {fn_node.name},
        is_entry=True,
    )


def _compile_stmt_list(
    stmts: Sequence[ast.stmt],
    local_env: Dict[str, SymExpr],
    path_guard: str,
    acc_err: str,
    mod_ctx: _ModuleContext,
    call_stack: FrozenSet[str],
    is_entry: bool = False,
) -> SymExpr:
    """Compile sequential Python statements preserving EVERY side-effecting exception guard."""
    env = dict(local_env)
    cur_err = acc_err

    for idx, st in enumerate(stmts):
        if idx == 0 and is_entry and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.Expr):
            e_sym = _compile_expr(st.value, env, mod_ctx, call_stack)
            cur_err = _smt_or(cur_err, _smt_and(path_guard, e_sym.err))
            continue
        if isinstance(st, ast.Assign):
            if len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name):
                raise UnsupportedPythonConstruct("Tuple/attribute/subscript assignment unsupported")
            target_nm = st.targets[0].id
            rhs_sym = _compile_expr(st.value, env, mod_ctx, call_stack)
            cur_err = _smt_or(cur_err, _smt_and(path_guard, rhs_sym.err))
            env[target_nm] = SymExpr(val=rhs_sym.val, err="false", sort=rhs_sym.sort)
            continue
        if isinstance(st, ast.AnnAssign):
            if not _is_safe_type_annotation(st.annotation):
                raise UnsupportedPythonConstruct("Side-effecting local type annotation")
            if not isinstance(st.target, ast.Name) or st.value is None:
                raise UnsupportedPythonConstruct("Unsupported AnnAssign")
            target_nm = st.target.id
            rhs_sym = _compile_expr(st.value, env, mod_ctx, call_stack)
            cur_err = _smt_or(cur_err, _smt_and(path_guard, rhs_sym.err))
            env[target_nm] = SymExpr(val=rhs_sym.val, err="false", sort=rhs_sym.sort)
            continue
        if isinstance(st, ast.AugAssign):
            if not isinstance(st.target, ast.Name) or env.get(st.target.id) is None:
                raise UnsupportedPythonConstruct("Unbound or non-Name AugAssign")
            prev_sym = env[st.target.id]
            synthesized = ast.BinOp(
                left=ast.Name(id=st.target.id, ctx=ast.Load()),
                op=st.op,
                right=st.value,
            )
            rhs_sym = _compile_expr(synthesized, env, mod_ctx, call_stack)
            cur_err = _smt_or(cur_err, _smt_and(path_guard, _smt_or(prev_sym.err, rhs_sym.err)))
            env[st.target.id] = SymExpr(val=rhs_sym.val, err="false", sort=rhs_sym.sort)
            continue
        if isinstance(st, ast.Return):
            if st.value is None:
                raise UnsupportedPythonConstruct("None return outside Int/Bool fragment")
            ret_sym = _compile_expr(st.value, env, mod_ctx, call_stack)
            total_err = _smt_or(cur_err, _smt_and(path_guard, ret_sym.err))
            return SymExpr(val=ret_sym.val, err=total_err, sort=ret_sym.sort)
        if isinstance(st, ast.If):
            cond_sym = _compile_expr(st.test, env, mod_ctx, call_stack)
            if cond_sym.sort != "Bool":
                raise UnsupportedPythonConstruct("Non-boolean `if` condition truthiness coercion")
            cur_err = _smt_or(cur_err, _smt_and(path_guard, cond_sym.err))
            safe_guard = _smt_and(path_guard, _smt_not(cond_sym.err))
            rem = list(stmts[idx + 1 :])
            then_res = _compile_stmt_list(
                list(st.body) + rem,
                dict(env),
                _smt_and(safe_guard, cond_sym.val),
                cur_err,
                mod_ctx,
                call_stack,
                is_entry=False,
            )
            else_res = _compile_stmt_list(
                list(st.orelse) + rem,
                dict(env),
                _smt_and(safe_guard, _smt_not(cond_sym.val)),
                cur_err,
                mod_ctx,
                call_stack,
                is_entry=False,
            )
            if then_res.sort != else_res.sort:
                raise UnsupportedPythonConstruct("Heterogeneous return sorts across if/else branches")
            merged_err = _smt_or(cur_err, _smt_ite(cond_sym.val, then_res.err, else_res.err))
            merged_val = _smt_ite(cond_sym.val, then_res.val, else_res.val)
            return SymExpr(val=merged_val, err=merged_err, sort=then_res.sort)

        raise UnsupportedPythonConstruct(f"Unsupported statement '{type(st).__name__}'")

    raise UnsupportedPythonConstruct("Implicit `return None` fallthrough path")


def _compile_expr(
    node: ast.AST,
    local_env: Dict[str, SymExpr],
    mod_ctx: _ModuleContext,
    call_stack: FrozenSet[str],
) -> SymExpr:
    """Compile an AST expression to total `(val, err, sort)` without losing exception guards."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return SymExpr(val="true" if node.value else "false", err="false", sort="Bool")
        if isinstance(node.value, int):
            v_str = str(node.value) if node.value >= 0 else f"(- {abs(node.value)})"
            return SymExpr(val=v_str, err="false", sort="Int")
        raise UnsupportedPythonConstruct(f"Unsupported constant literal {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in local_env:
            if local_env[node.id] is None:
                raise UnsupportedPythonConstruct(f"Potential UnboundLocalError for lexical local '{node.id}'")
            return local_env[node.id]
        if node.id in mod_ctx.global_consts and node.id not in mod_ctx.duplicate_or_unsupported_defs:
            return mod_ctx.global_consts[node.id]
        raise UnsupportedPythonConstruct(f"Unbound or non-constant symbol '{node.id}'")

    if isinstance(node, ast.UnaryOp):
        sub = _compile_expr(node.operand, local_env, mod_ctx, call_stack)
        if isinstance(node.op, ast.USub) and sub.sort == "Int":
            return SymExpr(val=f"(- {sub.val})", err=sub.err, sort="Int")
        if isinstance(node.op, ast.UAdd) and sub.sort == "Int":
            return sub
        if isinstance(node.op, ast.Not) and sub.sort == "Bool":
            return SymExpr(val=_smt_not(sub.val), err=sub.err, sort="Bool")
        raise UnsupportedPythonConstruct(f"Unsupported UnaryOp {type(node.op).__name__} on {sub.sort}")

    if isinstance(node, ast.BinOp):
        lv = _compile_expr(node.left, local_env, mod_ctx, call_stack)
        rv = _compile_expr(node.right, local_env, mod_ctx, call_stack)
        if lv.sort != "Int" or rv.sort != "Int":
            raise UnsupportedPythonConstruct(f"Non-integer BinOp ({lv.sort}, {rv.sort})")
        both_err = _smt_or(lv.err, rv.err)
        if isinstance(node.op, ast.Add):
            return SymExpr(val=f"(+ {lv.val} {rv.val})", err=both_err, sort="Int")
        if isinstance(node.op, ast.Sub):
            return SymExpr(val=f"(- {lv.val} {rv.val})", err=both_err, sort="Int")
        if isinstance(node.op, ast.Mult):
            return SymExpr(val=f"(* {lv.val} {rv.val})", err=both_err, sort="Int")
        if isinstance(node.op, ast.FloorDiv):
            div_zero = f"(= {rv.val} 0)"
            py_fdiv = f"(ite (> {rv.val} 0) (div {lv.val} {rv.val}) (div (- {lv.val}) (- {rv.val})))"
            return SymExpr(val=py_fdiv, err=_smt_or(both_err, div_zero), sort="Int")
        if isinstance(node.op, ast.Mod):
            div_zero = f"(= {rv.val} 0)"
            py_mod = f"(ite (> {rv.val} 0) (mod {lv.val} {rv.val}) (- (mod (- {lv.val}) (- {rv.val}))))"
            return SymExpr(val=py_mod, err=_smt_or(both_err, div_zero), sort="Int")
        raise UnsupportedPythonConstruct(f"Unsupported BinOp {type(node.op).__name__}")

    if isinstance(node, ast.BoolOp):
        if len(node.values) < 2:
            raise UnsupportedPythonConstruct("Degenerate BoolOp")
        acc = _compile_expr(node.values[0], local_env, mod_ctx, call_stack)
        if acc.sort != "Bool":
            raise UnsupportedPythonConstruct("Value-returning non-Bool short-circuit BoolOp")
        for nxt_ast in node.values[1:]:
            nxt = _compile_expr(nxt_ast, local_env, mod_ctx, call_stack)
            if nxt.sort != "Bool":
                raise UnsupportedPythonConstruct("Value-returning non-Bool short-circuit BoolOp")
            if isinstance(node.op, ast.And):
                nxt_reached_err = _smt_and(_smt_and(_smt_not(acc.err), acc.val), nxt.err)
                acc = SymExpr(
                    val=_smt_and(acc.val, nxt.val),
                    err=_smt_or(acc.err, nxt_reached_err),
                    sort="Bool",
                )
            elif isinstance(node.op, ast.Or):
                nxt_reached_err = _smt_and(_smt_and(_smt_not(acc.err), _smt_not(acc.val)), nxt.err)
                acc = SymExpr(
                    val=_smt_or(acc.val, nxt.val),
                    err=_smt_or(acc.err, nxt_reached_err),
                    sort="Bool",
                )
            else:
                raise UnsupportedPythonConstruct("Unknown BoolOp")
        return acc

    if isinstance(node, ast.Compare):
        left_sym = _compile_expr(node.left, local_env, mod_ctx, call_stack)
        res_val = "true"
        res_err = left_sym.err
        active_guard = _smt_not(left_sym.err)
        cur_left = left_sym
        op_map = {ast.Eq: "=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}

        for op, comp_ast in zip(node.ops, node.comparators):
            right_sym = _compile_expr(comp_ast, local_env, mod_ctx, call_stack)
            if cur_left.sort != right_sym.sort:
                raise UnsupportedPythonConstruct("Cross-sort comparison")
            if cur_left.sort == "Bool" and not isinstance(op, (ast.Eq, ast.NotEq)):
                raise UnsupportedPythonConstruct("Ordered comparison on Bool")
            if type(op) in op_map:
                cmp_v = f"({op_map[type(op)]} {cur_left.val} {right_sym.val})"
            elif isinstance(op, ast.NotEq):
                cmp_v = f"(not (= {cur_left.val} {right_sym.val}))"
            else:
                raise UnsupportedPythonConstruct(f"Unsupported Compare op {type(op).__name__}")
            res_err = _smt_or(res_err, _smt_and(active_guard, right_sym.err))
            res_val = _smt_and(res_val, cmp_v)
            active_guard = _smt_and(_smt_and(active_guard, _smt_not(right_sym.err)), cmp_v)
            cur_left = right_sym
        return SymExpr(val=res_val, err=res_err, sort="Bool")

    if isinstance(node, ast.IfExp):
        c_sym = _compile_expr(node.test, local_env, mod_ctx, call_stack)
        if c_sym.sort != "Bool":
            raise UnsupportedPythonConstruct("Non-boolean conditional expression test")
        t_sym = _compile_expr(node.body, local_env, mod_ctx, call_stack)
        e_sym = _compile_expr(node.orelse, local_env, mod_ctx, call_stack)
        if t_sym.sort != e_sym.sort:
            raise UnsupportedPythonConstruct("Heterogeneous IfExp branch sorts")
        branch_err = _smt_ite(c_sym.val, t_sym.err, e_sym.err)
        tot_err = _smt_or(c_sym.err, _smt_and(_smt_not(c_sym.err), branch_err))
        return SymExpr(val=_smt_ite(c_sym.val, t_sym.val, e_sym.val), err=tot_err, sort=t_sym.sort)

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if fn_name in local_env:
            raise UnsupportedPythonConstruct(f"Higher-order local callable '{fn_name}'")
        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
            raise UnsupportedPythonConstruct("Variadic *args/**kwargs call unpacking")

        pos_compiled = [_compile_expr(a, local_env, mod_ctx, call_stack) for a in node.args]
        kw_compiled = {str(kw.arg): _compile_expr(kw.value, local_env, mod_ctx, call_stack) for kw in node.keywords}

        if fn_name in mod_ctx.functions:
            return _bind_and_compile_function_call(
                mod_ctx.functions[fn_name],
                pos_compiled,
                kw_compiled,
                mod_ctx,
                call_stack,
            )
        if fn_name in mod_ctx.global_consts:
            raise CallBindingTypeError(f"TypeError: global value '{fn_name}' is not callable")
        if fn_name in mod_ctx.duplicate_or_unsupported_defs:
            raise UnsupportedPythonConstruct(f"Call to shadowed or non-inlinable module symbol '{fn_name}'")

        if not kw_compiled:
            if fn_name == "int" and len(pos_compiled) == 1 and pos_compiled[0].sort == "Int":
                return pos_compiled[0]
            if fn_name == "abs" and len(pos_compiled) == 1 and pos_compiled[0].sort == "Int":
                a0 = pos_compiled[0]
                return SymExpr(val=f"(ite (>= {a0.val} 0) {a0.val} (- {a0.val}))", err=a0.err, sort="Int")
            if fn_name == "max" and len(pos_compiled) == 2 and all(x.sort == "Int" for x in pos_compiled):
                a0, a1 = pos_compiled
                return SymExpr(
                    val=f"(ite (>= {a0.val} {a1.val}) {a0.val} {a1.val})",
                    err=_smt_or(a0.err, a1.err),
                    sort="Int",
                )
            if fn_name == "min" and len(pos_compiled) == 2 and all(x.sort == "Int" for x in pos_compiled):
                a0, a1 = pos_compiled
                return SymExpr(
                    val=f"(ite (<= {a0.val} {a1.val}) {a0.val} {a1.val})",
                    err=_smt_or(a0.err, a1.err),
                    sort="Int",
                )

        raise UnsupportedPythonConstruct(f"External or unsupported call '{fn_name}'")

    raise UnsupportedPythonConstruct(f"Unsupported AST expression '{type(node).__name__}'")


def normalize_total_sexpr(sexpr: str) -> str:
    """Sound total algebraic normalizer over SMT-LIB2 terms (applied after separating `err` from `val`)."""
    toks = sexpr.replace("(", " ( ").replace(")", " ) ").split()
    if not toks:
        return ""
    pos = [0]

    def _has_div_mod(node) -> bool:
        if isinstance(node, list):
            return any(x in ("div", "mod") or _has_div_mod(x) for x in node)
        return node in ("div", "mod")

    def _parse():
        t = toks[pos[0]]
        pos[0] += 1
        if t == "(":
            lst = []
            while pos[0] < len(toks) and toks[pos[0]] != ")":
                lst.append(_parse())
            if pos[0] < len(toks):
                pos[0] += 1
            return _simp(lst)
        return t

    def _as_int(node) -> Optional[int]:
        if isinstance(node, str) and node.isdigit():
            return int(node)
        if isinstance(node, list) and len(node) == 2 and node[0] == "-" and isinstance(node[1], str) and node[1].isdigit():
            return -int(node[1])
        return None

    def _int_node(val: int):
        return str(val) if val >= 0 else ["-", str(abs(val))]

    def _emit(node) -> str:
        if isinstance(node, list):
            return "(" + " ".join(_emit(x) for x in node) + ")"
        return str(node)

    def _is_neg_of(a, b) -> bool:
        return (isinstance(a, list) and len(a) == 2 and a[0] == "not" and a[1] == b) or (
            isinstance(b, list) and len(b) == 2 and b[0] == "not" and b[1] == a
        )

    def _simp(node):
        if not isinstance(node, list) or not node:
            return node
        op = node[0]
        args = [_simp(a) for a in node[1:]]

        if op == "+" and len(args) == 2:
            i0, i1 = _as_int(args[0]), _as_int(args[1])
            if i0 is not None and i1 is not None:
                return _int_node(i0 + i1)
            if i1 == 0:
                return args[0]
            if i0 == 0:
                return args[1]
            if _emit(args[1]) < _emit(args[0]):
                args = [args[1], args[0]]
        elif op == "-" and len(args) == 2:
            i0, i1 = _as_int(args[0]), _as_int(args[1])
            if i0 is not None and i1 is not None:
                return _int_node(i0 - i1)
            if i1 == 0:
                return args[0]
            if args[0] == args[1] and not _has_div_mod(args[0]):
                return "0"
        elif op == "-" and len(args) == 1:
            i0 = _as_int(args[0])
            if i0 is not None:
                return _int_node(-i0)
        elif op == "*" and len(args) == 2:
            i0, i1 = _as_int(args[0]), _as_int(args[1])
            if i0 is not None and i1 is not None:
                return _int_node(i0 * i1)
            if i1 == 1:
                return args[0]
            if i0 == 1:
                return args[1]
            if i0 == 0 and not _has_div_mod(args[1]):
                return "0"
            if i1 == 0 and not _has_div_mod(args[0]):
                return "0"
            if _emit(args[1]) < _emit(args[0]):
                args = [args[1], args[0]]
        elif op == "=" and len(args) == 2:
            if args[0] == args[1] and not _has_div_mod(args[0]):
                return "true"
            i0, i1 = _as_int(args[0]), _as_int(args[1])
            if i0 is not None and i1 is not None:
                return "true" if i0 == i1 else "false"
        elif op == "not" and len(args) == 1:
            if args[0] == "true":
                return "false"
            if args[0] == "false":
                return "true"
            if isinstance(args[0], list) and len(args[0]) == 2 and args[0][0] == "not":
                return args[0][1]
        elif op == "and" and len(args) == 2:
            if "false" in args:
                return "false"
            if args[0] == "true":
                return args[1]
            if args[1] == "true":
                return args[0]
            if args[0] == args[1]:
                return args[0]
            if _is_neg_of(args[0], args[1]) and not _has_div_mod(args[0]):
                return "false"
        elif op == "or" and len(args) == 2:
            if "true" in args:
                return "true"
            if args[0] == "false":
                return args[1]
            if args[1] == "false":
                return args[0]
            if args[0] == args[1]:
                return args[0]
            if _is_neg_of(args[0], args[1]) and not _has_div_mod(args[0]):
                return "true"
        elif op == "ite" and len(args) == 3:
            if args[0] == "true":
                return args[1]
            if args[0] == "false":
                return args[2]
            if args[1] == args[2]:
                return args[1]
        return [op] + args

    return _emit(_parse())



_PARSED_MODULE_CACHE: Dict[str, Tuple[ast.Module, _ModuleContext, Dict[str, str]]] = {}


def _get_cached_parsed_module(source: str) -> Tuple[ast.Module, _ModuleContext, Dict[str, str]]:
    import hashlib
    key = hashlib.sha256(source.encode("utf-8")).hexdigest()
    cached = _PARSED_MODULE_CACHE.get(key)
    if cached is not None:
        return cached
    tree = ast.parse(source)
    # ast.parse alone accepts several forms rejected by Python's compiler,
    # including duplicate parameters and return outside a function. No execution.
    compile(tree, "<trusted-vc-static-validation>", "exec", dont_inherit=True)
    ctx = _build_module_context(tree)
    seg_map: Dict[str, str] = {}
    lines = source.splitlines(keepends=True)
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s_ln = n.lineno - 1
            e_ln = getattr(n, "end_lineno", n.lineno)
            seg_map[n.name] = "".join(lines[s_ln:e_ln])
    if len(_PARSED_MODULE_CACHE) >= 16:
        _PARSED_MODULE_CACHE.clear()
    _PARSED_MODULE_CACHE[key] = (tree, ctx, seg_map)
    return tree, ctx, seg_map


def _established_boundary_arguments(
    ctx_o: _ModuleContext, ctx_e: _ModuleContext, producer: str, consumer: str,
) -> None:
    """Establish supplied Int sorts without trusting annotations as runtime types.

    This deliberately narrow check accepts closed, pure argument expressions.
    It does not infer a type for a consumer parameter or local assignment. The
    latter needs an independently declared input contract or flow analysis.
    Every call is inspected, not just the deduplicated arity projection.
    """
    if ctx_o.has_unmodeled_toplevel_exec or ctx_e.has_unmodeled_toplevel_exec:
        raise UnsupportedPythonConstruct("Unsupported module-definition evaluation")
    fo, fe = ctx_o.functions.get(consumer), ctx_e.functions.get(consumer)
    if fo is None or fe is None:
        raise UnsupportedPythonConstruct("Consumer is not an indexed supported function")
    if ast.dump(fo, include_attributes=False) != ast.dump(fe, include_attributes=False):
        raise UnsupportedPythonConstruct("Consumer source is not structurally frozen")
    for fn in (fo, fe):
        if any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda))
               for st in fn.body for n in ast.walk(st)):
            raise UnsupportedPythonConstruct("Nested consumer scopes need separate binding analysis")
        if producer in _lexical_local_names(fn):
            raise UnsupportedPythonConstruct("Producer reference is lexically shadowed in consumer")
    calls_o = [n for n in ast.walk(fo) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Name) and n.func.id == producer]
    calls_e = [n for n in ast.walk(fe) if isinstance(n, ast.Call)
               and isinstance(n.func, ast.Name) and n.func.id == producer]
    if not calls_o or len(calls_o) != len(calls_e):
        raise UnsupportedPythonConstruct("No corresponding direct boundary calls")
    env_o = {name: None for name in _lexical_local_names(fo)}
    env_e = {name: None for name in _lexical_local_names(fe)}
    for co, ce in zip(calls_o, calls_e):
        for call in (co, ce):
            if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                raise UnsupportedPythonConstruct("Unpacked boundary arguments")
        args_o = list(co.args) + [k.value for k in co.keywords]
        args_e = list(ce.args) + [k.value for k in ce.keywords]
        for ao, ae in zip(args_o, args_e):
            so = _compile_expr(ao, env_o, ctx_o, frozenset())
            se = _compile_expr(ae, env_e, ctx_e, frozenset())
            if so.sort != "Int" or se.sort != "Int":
                raise UnsupportedPythonConstruct("Actual supplied argument is not an established exact Int")
            if normalize_total_sexpr(so.err) != "false" or normalize_total_sexpr(se.err) != "false":
                raise UnsupportedPythonConstruct("Actual argument evaluation may raise")
            if normalize_total_sexpr(so.val) != normalize_total_sexpr(se.val):
                raise UnsupportedPythonConstruct("Actual boundary argument value changed")


def compile_and_prove_trusted_python_cut_vc(
    orig_module_source: str,
    edit_module_source: str,
    producer_unit: str,
    consumer_unit: str,
    prover_backend: str = "auto",  # 'auto' | 'force_z3' | 'force_symbolic'
) -> TrustedCutVCResult:
    """Trusted end-to-end Cut-Edge VC Builder & Prover over actual call sites in frozen `consumer_unit`."""
    try:
        _, ctx_o, _ = _get_cached_parsed_module(orig_module_source)
        tree_e, ctx_e, segs_e = _get_cached_parsed_module(edit_module_source)
    except SyntaxError as exc:
        return TrustedCutVCResult(
            producer_unit, consumer_unit, (), "VIOLATED", "syntax_error", "", "", "", {"detail": str(exc)}
        )

    cons_src = segs_e.get(consumer_unit, edit_module_source)

    ref_mode, projections = extract_consumer_call_projections(cons_src or edit_module_source, producer_unit)
    if ref_mode == "DYNAMIC_OR_ALIASED":
        return TrustedCutVCResult(
            producer_unit,
            consumer_unit,
            (),
            "UNKNOWN",
            "dynamic_or_first_class_reference",
            "",
            "",
            "",
            {"detail": f"Consumer '{consumer_unit}' aliases or unpacks '{producer_unit}' dynamically"},
        )

    if producer_unit in ctx_o.duplicate_or_unsupported_defs or producer_unit in ctx_e.duplicate_or_unsupported_defs:
        return TrustedCutVCResult(
            producer_unit,
            consumer_unit,
            tuple(p.canonical_id() for p in projections),
            "UNKNOWN",
            "unsupported_producer_definition",
            "",
            "",
            "",
            {"detail": f"Producer '{producer_unit}' uses decorators, async/yield, unsafe annotations, or duplicate defs"},
        )

    fn_o = ctx_o.functions.get(producer_unit)
    fn_e = ctx_e.functions.get(producer_unit)
    if fn_o is None or fn_e is None:
        return TrustedCutVCResult(
            producer_unit,
            consumer_unit,
            tuple(p.canonical_id() for p in projections),
            "VIOLATED",
            "missing_producer_function",
            "",
            "",
            "",
            {"detail": f"Function '{producer_unit}' missing in original or edited module"},
        )

    try:
        _established_boundary_arguments(ctx_o, ctx_e, producer_unit, consumer_unit)
    except (UnsupportedPythonConstruct, CallBindingTypeError) as exc:
        return TrustedCutVCResult(
            producer_unit, consumer_unit, tuple(p.canonical_id() for p in projections),
            "UNKNOWN", "argument_domain_not_established", "", "", "", {"detail": str(exc)},
        )

    # Static PEP 570/3102 call-binding check across every observed call site in `consumer_unit`
    for proj in projections:
        st_o, _ = check_static_call_compatibility(fn_o, proj)
        st_e, rsn_e = check_static_call_compatibility(fn_e, proj)
        if st_o == "OK" and st_e == "VIOLATED":
            return TrustedCutVCResult(
                producer_unit,
                consumer_unit,
                tuple(p.canonical_id() for p in projections),
                "VIOLATED",
                "call_binding_type_error",
                "",
                "",
                "",
                {"projection": proj.canonical_id(), "detail": rsn_e},
            )

    # All supplied argument sorts were established above from actual expressions;
    # literal defaults retain their separately compiled Int/Bool sorts. Neither
    # annotations nor the presence of arithmetic establish a runtime input type.

    all_smt_scripts: List[str] = []
    orig_summaries: List[str] = []
    edit_summaries: List[str] = []
    used_engine = ""

    for p_idx, proj in enumerate(projections):
        sym_pos = [
            SymExpr(val=f"arg_p{p_idx}_{i}", err="false", sort="Int")
            for i in range(proj.num_positional)
        ]
        sym_kw = {
            kw: SymExpr(val=f"arg_kw{p_idx}_{kw}", err="false", sort="Int")
            for kw in proj.keyword_names
        }
        var_names = [f"arg_p{p_idx}_{i}" for i in range(proj.num_positional)] + [
            f"arg_kw{p_idx}_{kw}" for kw in proj.keyword_names
        ]

        try:
            res_o = _bind_and_compile_function_call(fn_o, sym_pos, sym_kw, ctx_o, frozenset())
            res_e = _bind_and_compile_function_call(fn_e, sym_pos, sym_kw, ctx_e, frozenset())
        except CallBindingTypeError as b_exc:
            return TrustedCutVCResult(
                producer_unit,
                consumer_unit,
                tuple(p.canonical_id() for p in projections),
                "VIOLATED",
                "call_binding_type_error",
                "",
                "",
                "",
                {"projection": proj.canonical_id(), "detail": str(b_exc)},
            )
        except UnsupportedPythonConstruct as u_exc:
            return TrustedCutVCResult(
                producer_unit,
                consumer_unit,
                tuple(p.canonical_id() for p in projections),
                "UNKNOWN",
                "unsupported_construct_in_vc",
                "",
                "",
                "",
                {"projection": proj.canonical_id(), "detail": str(u_exc)},
            )

        if res_o.sort != res_e.sort:
            return TrustedCutVCResult(
                producer_unit,
                consumer_unit,
                tuple(p.canonical_id() for p in projections),
                "VIOLATED",
                "return_sort_mismatch",
                "",
                f"{res_o.sort}:{res_o.val}",
                f"{res_e.sort}:{res_e.val}",
                {"detail": f"Return sort changed from {res_o.sort} to {res_e.sort}"},
            )

        norm_err_o = normalize_total_sexpr(res_o.err)
        norm_err_e = normalize_total_sexpr(res_e.err)
        norm_val_o = normalize_total_sexpr(res_o.val)
        norm_val_e = normalize_total_sexpr(res_e.val)

        orig_summaries.append(f"[{proj.canonical_id()}] err={norm_err_o}; val={norm_val_o}")
        edit_summaries.append(f"[{proj.canonical_id()}] err={norm_err_e}; val={norm_val_e}")

        smt_lines = ["(set-logic ALL)"]
        for vn in var_names:
            smt_lines.append(f"(declare-const {vn} Int)")
        smt_lines.extend([
            f"(define-fun err_orig () Bool {res_o.err})",
            f"(define-fun err_edit () Bool {res_e.err})",
            f"(define-fun val_orig () {res_o.sort} {res_o.val})",
            f"(define-fun val_edit () {res_e.sort} {res_e.val})",
            "(assert (or (not (= err_orig err_edit)) (and (not err_orig) (not (= val_orig val_edit)))))",
            "(check-sat)",
        ])
        smt_script = "\n".join(smt_lines)
        all_smt_scripts.append(smt_script)

        discharged_this_proj = False

        if prover_backend in ("auto", "force_z3"):
            try:
                import z3  # type: ignore
                solver = z3.Solver()
                solver.set("timeout", 2500)
                solver.from_string(smt_script)
                chk = solver.check()
                if chk == z3.unsat:
                    discharged_this_proj = True
                    used_engine = "z3_smt_unsat"
                elif chk == z3.sat:
                    mdl = solver.model()
                    witness = {str(d.name()): str(mdl[d]) for d in mdl.decls()}
                    return TrustedCutVCResult(
                        producer_unit,
                        consumer_unit,
                        tuple(p.canonical_id() for p in projections),
                        "VIOLATED",
                        "z3_smt_sat_counterexample",
                        smt_script,
                        " | ".join(orig_summaries),
                        " | ".join(edit_summaries),
                        {"projection": proj.canonical_id(), "witness": witness},
                    )
                else:
                    return TrustedCutVCResult(
                        producer_unit,
                        consumer_unit,
                        tuple(p.canonical_id() for p in projections),
                        "UNKNOWN",
                        "z3_smt_unknown_timeout",
                        smt_script,
                        " | ".join(orig_summaries),
                        " | ".join(edit_summaries),
                        None,
                    )
            except ImportError:
                if prover_backend == "force_z3":
                    raise
            except Exception as z_exc:
                if prover_backend == "force_z3":
                    raise
                return TrustedCutVCResult(
                    producer_unit,
                    consumer_unit,
                    tuple(p.canonical_id() for p in projections),
                    "UNKNOWN",
                    f"z3_error:{type(z_exc).__name__}",
                    smt_script,
                    " | ".join(orig_summaries),
                    " | ".join(edit_summaries),
                    None,
                )

        if not discharged_this_proj and prover_backend in ("auto", "force_symbolic"):
            if norm_err_o == norm_err_e and norm_val_o == norm_val_e:
                discharged_this_proj = True
                used_engine = "symbolic_total_normalizer"
            elif norm_err_o == "false" and norm_err_e == "true":
                return TrustedCutVCResult(
                    producer_unit,
                    consumer_unit,
                    tuple(p.canonical_id() for p in projections),
                    "VIOLATED",
                    "symbolic_unconditional_exception_refutation",
                    smt_script,
                    " | ".join(orig_summaries),
                    " | ".join(edit_summaries),
                    {"projection": proj.canonical_id(), "detail": "Edited producer unconditionally raises exception"},
                )
            elif (
                not var_names
                and norm_err_o in ("true", "false")
                and norm_err_e in ("true", "false")
            ):
                if norm_err_o != norm_err_e or (norm_err_o == "false" and norm_val_o != norm_val_e):
                    return TrustedCutVCResult(
                        producer_unit,
                        consumer_unit,
                        tuple(p.canonical_id() for p in projections),
                        "VIOLATED",
                        "symbolic_closed_refutation",
                        smt_script,
                        " | ".join(orig_summaries),
                        " | ".join(edit_summaries),
                        {"projection": proj.canonical_id(), "orig": orig_summaries[-1], "edit": edit_summaries[-1]},
                    )

        if not discharged_this_proj:
            return TrustedCutVCResult(
                producer_unit,
                consumer_unit,
                tuple(p.canonical_id() for p in projections),
                "UNKNOWN",
                "undecided_symbolic_fallback",
                "\n\n".join(all_smt_scripts),
                " | ".join(orig_summaries),
                " | ".join(edit_summaries),
                None,
            )

    return TrustedCutVCResult(
        producer_unit,
        consumer_unit,
        tuple(p.canonical_id() for p in projections),
        "PROVED",
        used_engine or "symbolic_total_normalizer",
        "\n\n".join(all_smt_scripts),
        " | ".join(orig_summaries),
        " | ".join(edit_summaries),
        None,
        proved_scope=(
            "Producer return sort/value or ZeroDivisionError-class equivalence for all exact-int "
            "supplied arguments at the recorded direct-call shapes, with literal int/bool defaults. "
            "Actual boundary argument expressions are closed supported Int expressions with unchanged "
            "normal forms. Assumes correct translation/normalization and, for z3_smt_unsat, Z3; "
            "mathematical unbounded integers, ordinary builtins, closed-world pure execution, no "
            "reflection, dynamic dispatch, mutable state, external calls or nondeterminism. "
            "Exception messages, object identity, resource/time observations and unrestricted "
            "consumer/contextual equivalence are outside this result."
        ),
    )
