"""Phase 1.1 & Phase 4: Rich 12-Type Program Dependence Graph & Conservative Effect Analysis."""

from __future__ import annotations
import ast
import builtins
from collections import deque
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple


class EdgeType(str, Enum):
    """Twelve formal dependency categories required by ScopeLock V2 Phase 1.1."""
    CONTROL = "control"
    DATA_FLOW = "data_flow"
    FUNCTION_CALL = "function_call"
    INTERFACE_SIGNATURE = "interface_signature"
    TYPE_ANNOTATION = "type_annotation"
    SHARED_STATE = "shared_state"
    CONFIG_REFERENCE = "config_reference"
    SQL_COLUMN_LINEAGE = "sql_column_lineage"
    IAC_RESOURCE_DEP = "iac_resource_dep"
    TRANSITIVE = "transitive"
    CYCLIC = "cyclic"
    UNKNOWN_UNRESOLVED = "unknown_unresolved"


class ActivationCondition(str, Enum):
    """When a directed dependency edge (producer u -> consumer v) imposes an obligation on v."""
    ALWAYS = "always"
    ON_SIGNATURE_CHANGE = "on_signature_change"
    ON_TYPE_CHANGE = "on_type_change"
    ON_SCHEMA_COLUMN_CHANGE = "on_schema_column_change"
    ON_STATE_MUTATION = "on_state_mutation"
    ON_CONFIG_KEY_CHANGE = "on_config_key_change"
    CONSERVATIVE_UNKNOWN = "conservative_unknown"


@dataclass(frozen=True)
class DependencyEdge:
    """Directed edge u -> v meaning changes in producer u may affect dependent unit v."""
    source: str
    target: str
    edge_type: EdgeType
    provenance: str
    activation: ActivationCondition
    symbol: str = ""
    is_mandatory_on_activation: bool = True

    def to_dict(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "target": self.target,
            "edge_type": self.edge_type.value,
            "provenance": self.provenance,
            "activation": self.activation.value,
            "symbol": self.symbol,
            "is_mandatory_on_activation": self.is_mandatory_on_activation,
        }


@dataclass(frozen=True)
class UnitEffectSummary:
    """Conservative static effect summary for non-interference analysis (Phase 4.3)."""
    reads_globals: Tuple[str, ...] = ()
    writes_globals: Tuple[str, ...] = ()
    reads_config_keys: Tuple[str, ...] = ()
    has_dynamic_reflection: bool = False
    has_external_io_or_nondet: bool = False
    mutates_input_aliases: bool = False
    unresolved_references: Tuple[str, ...] = ()

    @property
    def is_pure_and_resolved(self) -> bool:
        return (
            not self.writes_globals
            and not self.has_dynamic_reflection
            and not self.has_external_io_or_nondet
            and not self.unresolved_references
            and not self.mutates_input_aliases
        )


@dataclass(frozen=True)
class ArtifactUnit:
    """Editable structural unit u in V."""
    unit_id: str
    domain: str
    unit_kind: str
    start_char: int
    end_char: int
    source_text: str
    signature_repr: str
    return_type_repr: str
    param_names: Tuple[str, ...]
    required_arity: int
    default_arity: int
    exported_symbols: Tuple[str, ...]
    referenced_symbols: Tuple[str, ...]
    token_estimate: int
    risk_weight: float
    effects: UnitEffectSummary = field(default_factory=UnitEffectSummary)


@dataclass
class ProgramDependenceGraph:
    """Typed multi-grammar dependence graph G = (V, E) with SCCs, cycle edges, and digest."""
    domain: str
    source_text: str
    units: Dict[str, ArtifactUnit]
    unit_order: List[str]
    edges: List[DependencyEdge] = field(default_factory=list)
    sccs: List[Tuple[str, ...]] = field(default_factory=list)
    unresolved_diagnostics: List[str] = field(default_factory=list)

    def outgoing_edges(
        self,
        unit_id: str,
        edge_types: Optional[Set[EdgeType]] = None,
        include_transitive: bool = False,
    ) -> List[DependencyEdge]:
        out: List[DependencyEdge] = []
        for e in self.edges:
            if e.source != unit_id:
                continue
            if not include_transitive and e.edge_type == EdgeType.TRANSITIVE:
                continue
            if edge_types is not None and e.edge_type not in edge_types:
                continue
            out.append(e)
        return out

    def incoming_edges(
        self,
        unit_id: str,
        edge_types: Optional[Set[EdgeType]] = None,
        include_transitive: bool = False,
    ) -> List[DependencyEdge]:
        inc: List[DependencyEdge] = []
        for e in self.edges:
            if e.target != unit_id:
                continue
            if not include_transitive and e.edge_type == EdgeType.TRANSITIVE:
                continue
            if edge_types is not None and e.edge_type not in edge_types:
                continue
            inc.append(e)
        return inc

    def dependents_of(self, unit_id: str) -> Set[str]:
        interface_types = {
            EdgeType.INTERFACE_SIGNATURE,
            EdgeType.FUNCTION_CALL,
            EdgeType.SQL_COLUMN_LINEAGE,
            EdgeType.IAC_RESOURCE_DEP,
            EdgeType.TYPE_ANNOTATION,
            EdgeType.UNKNOWN_UNRESOLVED,
        }
        return {e.target for e in self.outgoing_edges(unit_id, interface_types) if e.target != unit_id}

    def all_direct_neighbors(self, unit_id: str) -> Set[str]:
        return {e.target for e in self.outgoing_edges(unit_id, include_transitive=False) if e.target != unit_id}

    def reachable_from(self, seeds: Set[str]) -> Set[str]:
        visited = set(seeds)
        worklist = deque(seeds)
        while worklist:
            u = worklist.popleft()
            for v in self.all_direct_neighbors(u):
                if v not in visited:
                    visited.add(v)
                    worklist.append(v)
        return visited

    def ancestors_of(self, unit_id: str) -> Set[str]:
        visited = {unit_id}
        worklist = deque([unit_id])
        while worklist:
            curr = worklist.popleft()
            for e in self.incoming_edges(curr, include_transitive=False):
                if e.source not in visited:
                    visited.add(e.source)
                    worklist.append(e.source)
        return visited

    def has_unknown_affecting(self, unit_id: str) -> bool:
        anc = self.ancestors_of(unit_id)
        for u in anc:
            eff = self.units[u].effects
            if eff.has_dynamic_reflection or eff.unresolved_references:
                return True
        for e in self.edges:
            if e.target in anc and e.edge_type == EdgeType.UNKNOWN_UNRESOLVED:
                return True
        return False

    def shortest_witness_path(self, start: str, goal: str) -> List[Tuple[str, str, str]]:
        if start == goal:
            return []
        queue = deque([(start, [])])
        seen = {start}
        while queue:
            curr, path = queue.popleft()
            for e in sorted(
                self.outgoing_edges(curr, include_transitive=False),
                key=lambda x: (x.target, x.edge_type.value),
            ):
                if e.target == goal:
                    return path + [(curr, e.edge_type.value, e.target)]
                if e.target not in seen:
                    seen.add(e.target)
                    queue.append((e.target, path + [(curr, e.edge_type.value, e.target)]))
        return []

    def graph_digest(self) -> str:
        payload = {
            "schema": "dependency-model-audit-1",
            "domain": self.domain,
            "source_digest": hashlib.sha256(self.source_text.encode("utf-8")).hexdigest(),
            "unresolved_diagnostics": list(self.unresolved_diagnostics),
            "units": [
                {
                    "id": uid,
                    "start": self.units[uid].start_char,
                    "end": self.units[uid].end_char,
                    "sig": self.units[uid].signature_repr,
                    "source_digest": hashlib.sha256(self.units[uid].source_text.encode("utf-8")).hexdigest(),
                    "effects": asdict(self.units[uid].effects),
                    "token_estimate": self.units[uid].token_estimate,
                    "risk_weight": self.units[uid].risk_weight,
                }
                for uid in self.unit_order
            ],
            "edges": sorted(
                [e.to_dict() for e in self.edges if e.edge_type != EdgeType.TRANSITIVE],
                key=lambda d: (str(d["source"]), str(d["target"]), str(d["edge_type"]), str(d["symbol"])),
            ),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _tarjan_sccs(nodes: List[str], adj: Dict[str, Set[str]]) -> List[Tuple[str, ...]]:
    """Legacy API, now iterative Kosaraju to avoid recursion-depth failures."""
    reverse = {u: set() for u in nodes}
    for u in nodes:
        for v in adj.get(u, ()):
            reverse[v].add(u)
    seen, finish = set(), []
    for root in nodes:
        if root in seen:
            continue
        stack = [(root, False)]
        while stack:
            current, expanded = stack.pop()
            if expanded:
                finish.append(current)
            elif current not in seen:
                seen.add(current)
                stack.append((current, True))
                stack.extend((v, False) for v in sorted(adj.get(current, ()), reverse=True) if v not in seen)
    seen, components = set(), []
    for root in reversed(finish):
        if root in seen:
            continue
        component, stack = set(), [root]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current); component.add(current)
            stack.extend(reverse[current] - seen)
        components.append(tuple(sorted(component)))
    return components


def _finalize_graph_sccs_and_transitivity(pdg: ProgramDependenceGraph) -> ProgramDependenceGraph:
    adj: Dict[str, Set[str]] = {u: set() for u in pdg.unit_order}
    direct_pairs: Set[Tuple[str, str]] = set()
    for e in pdg.edges:
        if e.source in adj and e.target in adj and e.source != e.target:
            adj[e.source].add(e.target)
            direct_pairs.add((e.source, e.target))

    sccs = _tarjan_sccs(pdg.unit_order, adj)
    pdg.sccs = sccs
    scc_lookup: Dict[str, Tuple[str, ...]] = {}
    for comp in sccs:
        if len(comp) > 1:
            for u in comp:
                scc_lookup[u] = comp

    extra_edges: List[DependencyEdge] = []
    seen_cyclic: Set[Tuple[str, str]] = set()
    for e in pdg.edges:
        is_self_cycle = e.source == e.target
        is_mutual_cycle = e.source in scc_lookup and e.target in scc_lookup.get(e.source, ())
        if (is_self_cycle or is_mutual_cycle) and (e.source, e.target) not in seen_cyclic:
            seen_cyclic.add((e.source, e.target))
            extra_edges.append(
                DependencyEdge(
                    source=e.source,
                    target=e.target,
                    edge_type=EdgeType.CYCLIC,
                    provenance=f"SCC cycle annotation via {e.provenance}",
                    activation=e.activation,
                    symbol=e.symbol,
                    is_mandatory_on_activation=False,
                )
            )

    # Materialize multi-hop transitive edges cleanly (cap full quadratic materialization above 200 units for 10k-LOC speed)
    if len(pdg.unit_order) <= 200:
        for u in pdg.unit_order:
            visited = {u}
            frontier = deque(adj.get(u, set()))
            visited.update(frontier)
            hop2: Set[str] = set()
            while frontier:
                curr = frontier.popleft()
                for nxt in adj.get(curr, set()):
                    if nxt not in visited:
                        visited.add(nxt)
                        hop2.add(nxt)
                        frontier.append(nxt)
            for target in sorted(hop2):
                if (u, target) not in direct_pairs:
                    extra_edges.append(
                        DependencyEdge(
                            source=u,
                            target=target,
                            edge_type=EdgeType.TRANSITIVE,
                            provenance=f"transitive_closure({u}->{target})",
                            activation=ActivationCondition.ON_SIGNATURE_CHANGE,
                            symbol="",
                            is_mandatory_on_activation=False,
                        )
                    )

    pdg.edges.extend(extra_edges)
    return pdg


def _line_offsets(text: str) -> List[int]:
    offsets = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            offsets.append(idx + 1)
    return offsets


def _estimate_tokens(src: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\s\w]", src)))


_REFLECTION_FUNCS = {"eval", "exec", "compile", "__import__", "getattr", "setattr", "delattr", "globals", "locals"}
_NONDET_IO_FUNCS = {"open", "input", "print", "randint", "random", "choice", "sleep", "time", "urlopen"}
_PYTHON_BUILTINS = set(vars(builtins))  # modules and typing names require actual bindings


def extract_python_pdg(source: str) -> ProgramDependenceGraph:
    """Extract 12-category typed PDG and static effect summaries from Python source."""
    tree = ast.parse(source)
    compile(tree, "<scopelock-dependency-scope>", "exec")  # Validate scope; never execute.
    offsets = _line_offsets(source)
    lines = source.splitlines(keepends=True)

    state_globals: Dict[str, str] = {}     # state variable name -> 'state:<var>' unit_id
    callable_defs: Dict[str, str] = {}     # function/class name -> unit_id
    imported_names: Set[str] = set()
    units: Dict[str, ArtifactUnit] = {}
    order: List[str] = []
    edges: List[DependencyEdge] = []
    unresolved_diags: List[str] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    unresolved_diags.append(f"Wildcard import from {node.module} at line {node.lineno}")
                else:
                    imported_names.add(alias.asname or alias.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets: List[str] = []
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        targets.append(t.id)
            elif isinstance(node.target, ast.Name):
                targets.append(node.target.id)
            if targets:
                if any(sym in state_globals for sym in targets):
                    raise ValueError("Repeated top-level state binding is outside the static unit fragment")
                uid = f"state:{targets[0]}"
                s_line = node.lineno - 1
                e_line = getattr(node, "end_lineno", node.lineno)
                s_char = offsets[s_line]
                e_char = offsets[e_line] if e_line < len(offsets) else len(source)
                u_src = "".join(lines[s_line:e_line])
                for sym in targets:
                    state_globals[sym] = uid
                units[uid] = ArtifactUnit(
                    unit_id=uid,
                    domain="python",
                    unit_kind="module_state",
                    start_char=s_char,
                    end_char=e_char,
                    source_text=u_src,
                    signature_repr=f"state({','.join(targets)})",
                    return_type_repr="state",
                    param_names=(),
                    required_arity=0,
                    default_arity=0,
                    exported_symbols=tuple(targets),
                    referenced_symbols=(),
                    token_estimate=_estimate_tokens(u_src),
                    risk_weight=2.2,
                )
                order.append(uid)

    top_defs: List[Tuple[str, ast.AST]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in callable_defs or node.name in state_globals:
                raise ValueError("Duplicate top-level binding: " + node.name)
            top_defs.append((node.name, node))
            callable_defs[node.name] = node.name

    all_module_symbols = {**state_globals, **callable_defs}
    known_symbols = set(all_module_symbols.keys()) | imported_names | _PYTHON_BUILTINS

    unit_ast_meta: Dict[str, Dict[str, object]] = {}
    for uid, node in top_defs:
        s_line = node.lineno - 1
        if getattr(node, "decorator_list", None):
            s_line = min(d.lineno - 1 for d in node.decorator_list)
        e_line = getattr(node, "end_lineno", node.lineno)
        s_char = offsets[s_line]
        e_char = offsets[e_line] if e_line < len(offsets) else len(source)
        u_src = "".join(lines[s_line:e_line])

        param_names: List[str] = []
        req_arity = 0
        def_arity = 0
        ret_type_repr = "Any"
        type_refs: Set[str] = set()
        decorator_refs: Set[str] = set()

        for dec in getattr(node, "decorator_list", []):
            for sub in ast.walk(dec):
                if isinstance(sub, ast.Name):
                    decorator_refs.add(sub.id)

        posonly_names: List[str] = []
        kwonly_req_names: List[str] = []
        kwonly_opt_names: List[str] = []
        vararg_name = ""
        kwarg_name = ""
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            posonly_nodes = list(getattr(node.args, "posonlyargs", []))
            args = list(node.args.args)
            posonly_names = [a.arg for a in posonly_nodes]
            param_names = posonly_names + [a.arg for a in args]
            def_arity = len(node.args.defaults)
            req_arity = max(0, len(param_names) - def_arity)
            for kw_a, kw_d in zip(node.args.kwonlyargs, node.args.kw_defaults):
                if kw_d is None:
                    kwonly_req_names.append(kw_a.arg)
                else:
                    kwonly_opt_names.append(kw_a.arg)
            vararg_name = node.args.vararg.arg if node.args.vararg else ""
            kwarg_name = node.args.kwarg.arg if node.args.kwarg else ""
            for a in posonly_nodes + args + list(getattr(node.args, "kwonlyargs", [])):
                if a.annotation is not None:
                    for sub in ast.walk(a.annotation):
                        if isinstance(sub, ast.Name):
                            type_refs.add(sub.id)
            if node.returns is not None:
                ret_type_repr = ast.unparse(node.returns) if hasattr(ast, "unparse") else "Annotated"
                for sub in ast.walk(node.returns):
                    if isinstance(sub, ast.Name):
                        type_refs.add(sub.id)
            ret_keys: List[str] = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    for k in sub.value.keys:
                        if isinstance(k, ast.Constant) and isinstance(k.value, str):
                            ret_keys.append(k.value)
            sig_repr = (f"{uid}(posonly=[{','.join(posonly_names)}];pos=[{','.join(param_names)}];req={req_arity};def={def_arity};"f"kwreq=[{','.join(kwonly_req_names)}];kwopt=[{','.join(kwonly_opt_names)}];"f"var={vararg_name};kwvar={kwarg_name})->{ret_type_repr}")
            if node.args.defaults or any(d is not None for d in node.args.kw_defaults):
                sig_repr += ";defaults_ast=" + repr([ast.dump(d, include_attributes=False) if d is not None else None for d in list(node.args.defaults) + list(node.args.kw_defaults)])
            if ret_keys:
                sig_repr += f"{{{','.join(sorted(set(ret_keys)))}}}"
            u_kind = "function"
        else:
            bases = []
            for b in node.bases:
                if isinstance(b, ast.Name):
                    bases.append(b.id)
                    type_refs.add(b.id)
            methods = [m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            sig_repr = f"class:{uid}({','.join(bases)})[{','.join(methods)}]"
            u_kind = "class"

        local_assigned: Set[str] = set(param_names) | set(kwonly_req_names) | set(kwonly_opt_names) | ({vararg_name} if vararg_name else set()) | ({kwarg_name} if kwarg_name else set())
        explicit_globals: Set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, (ast.Global, ast.Nonlocal)):
                explicit_globals.update(sub.names)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                if sub.id not in explicit_globals:
                    local_assigned.add(sub.id)
            elif isinstance(sub, (ast.For, ast.comprehension)):
                for tn in ast.walk(sub.target):
                    if isinstance(tn, ast.Name):
                        local_assigned.add(tn.id)

        local_assigned.difference_update(explicit_globals)
        called_syms: Set[str] = set()
        control_guarded_calls: Set[str] = set()
        read_globals: Set[str] = set()
        written_globals: Set[str] = set(explicit_globals)
        config_keys: Set[str] = set()
        has_reflection = False
        has_io = False
        mutates_alias = False
        unresolved_syms: Set[str] = set()

        for sub in ast.walk(node):
            if isinstance(sub, (ast.If, ast.While, ast.Try)):
                for inner in ast.walk(sub):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name):
                        control_guarded_calls.add(inner.func.id)

        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                if isinstance(sub.func, ast.Name):
                    fn = sub.func.id
                    if fn in local_assigned:
                        unresolved_syms.add("indirect_or_shadowed_call:" + fn)
                    if fn in _REFLECTION_FUNCS:
                        has_reflection = True
                    if fn in _NONDET_IO_FUNCS:
                        has_io = True
                    called_syms.add(fn)
                elif isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                    # Attribute calls can invoke arbitrary descriptors/mutators.
                    # A six-method whitelist missed sort/reverse and alias effects.
                    unresolved_syms.add("attribute_call:" + ast.unparse(sub.func))
                    receiver_names = {n.id for n in ast.walk(sub.func.value) if isinstance(n, ast.Name)}
                    if receiver_names & (set(param_names) | set(kwonly_req_names) | set(kwonly_opt_names)):
                        mutates_alias = True
                    written_globals.update(receiver_names & set(state_globals))
                    if attr in ("append", "extend", "update", "pop", "remove", "clear"):
                        if isinstance(sub.func.value, ast.Name):
                            base_name = sub.func.value.id
                            if base_name in param_names:
                                mutates_alias = True
                            elif base_name in state_globals:
                                written_globals.add(base_name)
                    if attr in ("getenv", "get") and isinstance(sub.func.value, (ast.Name, ast.Attribute)):
                        val_str = ast.unparse(sub.func.value) if hasattr(ast, "unparse") else ""
                        if "environ" in val_str or "config" in val_str.lower() or "settings" in val_str.lower():
                            if sub.args and isinstance(sub.args[0], ast.Constant):
                                config_keys.add(str(sub.args[0].value))
                    if isinstance(sub.func.value, ast.Name) and sub.func.value.id in callable_defs:
                        called_syms.add(sub.func.value.id)
            elif isinstance(sub, ast.Subscript):
                if isinstance(sub.ctx, (ast.Store, ast.Del)):
                    unresolved_syms.add("unmodeled_subscript_mutation:" + ast.unparse(sub.value))
                    roots = {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)}
                    mutates_alias = mutates_alias or bool(roots & local_assigned)
                    written_globals.update(roots & set(state_globals))
                if isinstance(sub.value, (ast.Name, ast.Attribute)):
                    v_str = ast.unparse(sub.value) if hasattr(ast, "unparse") else ""
                    if ("environ" in v_str or v_str.isupper()) and isinstance(sub.slice, ast.Constant):
                        config_keys.add(str(sub.slice.value))
                    if isinstance(sub.ctx, (ast.Store, ast.Del)) and isinstance(sub.value, ast.Name):
                        if sub.value.id in param_names:
                            mutates_alias = True
                        elif sub.value.id in state_globals:
                            written_globals.add(sub.value.id)
            elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                unresolved_syms.add("attribute_mutation:" + ast.unparse(sub))
                roots = {n.id for n in ast.walk(sub.value) if isinstance(n, ast.Name)}
                written_globals.update(roots & set(state_globals))
                if roots & local_assigned:
                    mutates_alias = True
            elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
                unresolved_syms.add("unmodeled_descriptor_access:" + ast.unparse(sub))
            elif isinstance(sub, ast.AugAssign):
                roots = {n.id for n in ast.walk(sub.target) if isinstance(n, ast.Name)}
                if roots & (set(param_names) | set(kwonly_req_names) | set(kwonly_opt_names) | set(state_globals)):
                    unresolved_syms.add("potential_inplace_alias_mutation:" + ast.unparse(sub.target))
                    mutates_alias = mutates_alias or bool(roots & local_assigned)
                    written_globals.update(roots & set(state_globals))
            elif isinstance(sub, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Yield, ast.YieldFrom, ast.Await)):
                unresolved_syms.add("unsupported_nested_or_suspended_scope:" + type(sub).__name__)
            elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                nm = sub.id
                if nm not in local_assigned and nm != uid:
                    if nm in state_globals:
                        read_globals.add(nm)
                    elif nm in callable_defs:
                        called_syms.add(nm)
                    elif nm in imported_names:
                        unresolved_syms.add("imported_value:" + nm)
                    elif nm not in known_symbols:
                        unresolved_syms.add(nm)

        if isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef)):
            unresolved_syms.add("unsupported_unit_kind:" + type(node).__name__)
        if getattr(node, "decorator_list", ()):
            unresolved_syms.add("decorator_effect")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                if not isinstance(default, ast.Constant):
                    unresolved_syms.add("unmodeled_default_initialization")
        if imported_names:
            unresolved_syms.add("module_import_effects")
        for global_name in written_globals:
            if global_name not in state_globals:
                unresolved_syms.add("unmodeled_global_write:" + global_name)
        effects = UnitEffectSummary(
            reads_globals=tuple(sorted(read_globals)),
            writes_globals=tuple(sorted(written_globals)),
            reads_config_keys=tuple(sorted(config_keys)),
            has_dynamic_reflection=has_reflection,
            has_external_io_or_nondet=has_io,
            mutates_input_aliases=mutates_alias,
            unresolved_references=tuple(sorted(unresolved_syms)),
        )
        risk = 1.0 + (1.5 if written_globals else 0.0) + (2.5 if has_reflection else 0.0) + (0.8 if has_io else 0.0)
        all_refs = (called_syms | read_globals | written_globals | type_refs | decorator_refs) - {uid}

        units[uid] = ArtifactUnit(
            unit_id=uid,
            domain="python",
            unit_kind=u_kind,
            start_char=s_char,
            end_char=e_char,
            source_text=u_src,
            signature_repr=sig_repr,
            return_type_repr=ret_type_repr,
            param_names=tuple(param_names),
            required_arity=req_arity,
            default_arity=def_arity,
            exported_symbols=(uid,),
            referenced_symbols=tuple(sorted(all_refs)),
            token_estimate=_estimate_tokens(u_src),
            risk_weight=round(risk, 3),
            effects=effects,
        )
        order.append(uid)
        unit_ast_meta[uid] = {
            "called": called_syms,
            "control_calls": control_guarded_calls,
            "type_refs": type_refs,
            "decorator_refs": decorator_refs,
            "read_globals": read_globals,
            "written_globals": written_globals,
        }

    order.sort(key=lambda uid: units[uid].start_char)
    if any(units[a].end_char > units[b].start_char for a, b in zip(order, order[1:])):
        raise ValueError("Overlapping same-line structural units are unsupported")
    recognized = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom)
    module_effects = [type(node).__name__ + ":" + str(node.lineno) for node in tree.body
                      if not isinstance(node, recognized) and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))]
    if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in tree.body):
        module_effects.append("module_import_effects")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(not isinstance(t, ast.Name) for t in node.targets):
            module_effects.append("unsupported_assignment_target:" + str(node.lineno))
        if isinstance(node, ast.AnnAssign) and not isinstance(node.target, ast.Name):
            module_effects.append("unsupported_assignment_target:" + str(node.lineno))
    if module_effects:
        unresolved_diags.extend("Unsupported module effect " + item for item in module_effects)
        for uid in units:
            effect = units[uid].effects
            units[uid] = replace(units[uid], effects=replace(effect, unresolved_references=tuple(sorted(set(effect.unresolved_references) | {"module_scope_effect"}))))
    for state_uid in set(state_globals.values()):
        state_tree = ast.parse(units[state_uid].source_text)
        assignment = state_tree.body[0]
        try:
            # Literal parsing does not execute module code. References, operators,
            # calls and descriptors need a separate initialization/effect model.
            ast.literal_eval(assignment.value)
            if isinstance(assignment, ast.AnnAssign) and not (isinstance(assignment.annotation, ast.Name) and assignment.annotation.id in _PYTHON_BUILTINS):
                raise ValueError("unmodeled annotation initialization")
        except (TypeError, ValueError, SyntaxError):
            effect = units[state_uid].effects
            units[state_uid] = replace(units[state_uid], effects=replace(effect, unresolved_references=tuple(sorted(set(effect.unresolved_references) | {"unsupported_module_initializer"}))))
            unresolved_diags.append("Unsupported initializer in " + state_uid)

    for consumer_id, meta in unit_ast_meta.items():
        for callee in sorted(meta["called"]):  # type: ignore[arg-type]
            if callee in units:
                edges.append(
                    DependencyEdge(
                        source=callee,
                        target=consumer_id,
                        edge_type=EdgeType.FUNCTION_CALL,
                        provenance=f"call:{consumer_id}->{callee}",
                        activation=ActivationCondition.ON_SIGNATURE_CHANGE,
                        symbol=callee,
                    )
                )
                edges.append(
                    DependencyEdge(
                        source=callee,
                        target=consumer_id,
                        edge_type=EdgeType.INTERFACE_SIGNATURE,
                        provenance=f"sig_bind:{consumer_id}->{callee}",
                        activation=ActivationCondition.ON_SIGNATURE_CHANGE,
                        symbol=callee,
                    )
                )
                edges.append(
                    DependencyEdge(
                        source=callee,
                        target=consumer_id,
                        edge_type=EdgeType.DATA_FLOW,
                        provenance=f"return_flow:{callee}->{consumer_id}",
                        activation=ActivationCondition.ALWAYS,
                        symbol=callee,
                        is_mandatory_on_activation=False,
                    )
                )
                if callee in meta["control_calls"]:  # type: ignore[operator]
                    edges.append(
                        DependencyEdge(
                            source=callee,
                            target=consumer_id,
                            edge_type=EdgeType.CONTROL,
                            provenance=f"branch_guard:{consumer_id}->{callee}",
                            activation=ActivationCondition.ON_SIGNATURE_CHANGE,
                            symbol=callee,
                        )
                    )

        for dec_sym in sorted(meta["decorator_refs"]):  # type: ignore[arg-type]
            if dec_sym in units and dec_sym != consumer_id:
                edges.append(
                    DependencyEdge(
                        source=dec_sym,
                        target=consumer_id,
                        edge_type=EdgeType.CONTROL,
                        provenance=f"decorator:@{dec_sym} on {consumer_id}",
                        activation=ActivationCondition.ON_SIGNATURE_CHANGE,
                        symbol=dec_sym,
                    )
                )

        for tref in sorted(meta["type_refs"]):  # type: ignore[arg-type]
            target_unit = all_module_symbols.get(tref)
            if target_unit and target_unit in units and target_unit != consumer_id:
                edges.append(
                    DependencyEdge(
                        source=target_unit,
                        target=consumer_id,
                        edge_type=EdgeType.TYPE_ANNOTATION,
                        provenance=f"type_ref:{consumer_id} uses {tref}",
                        activation=ActivationCondition.ON_TYPE_CHANGE,
                        symbol=tref,
                    )
                )

        for gsym in sorted(meta["read_globals"] | meta["written_globals"]):  # type: ignore[operator]
            state_uid = state_globals.get(gsym)
            if state_uid and state_uid in units and state_uid != consumer_id:
                is_cfg = gsym.isupper() and ("CONFIG" in gsym or "SETTINGS" in gsym or "ENV" in gsym)
                edges.append(
                    DependencyEdge(
                        source=state_uid,
                        target=consumer_id,
                        edge_type=EdgeType.CONFIG_REFERENCE if is_cfg else EdgeType.SHARED_STATE,
                        provenance=f"global_access:{consumer_id} accesses {gsym}",
                        activation=(
                            ActivationCondition.ON_CONFIG_KEY_CHANGE
                            if is_cfg
                            else ActivationCondition.ON_STATE_MUTATION
                        ),
                        symbol=gsym,
                    )
                )

        for gsym in sorted(meta["written_globals"]):  # type: ignore[arg-type]
            for other_id, other_meta in unit_ast_meta.items():
                if other_id != consumer_id and gsym in (other_meta["read_globals"] | other_meta["written_globals"]):  # type: ignore[operator]
                    edges.append(
                        DependencyEdge(
                            source=consumer_id,
                            target=other_id,
                            edge_type=EdgeType.SHARED_STATE,
                            provenance=f"shared_global_mutation:{consumer_id} writes {gsym} read by {other_id}",
                            activation=ActivationCondition.ON_STATE_MUTATION,
                            symbol=gsym,
                        )
                    )

        eff = units[consumer_id].effects
        if eff.has_dynamic_reflection:
            unresolved_diags.append(f"Dynamic reflection in {consumer_id}")
            for prod_id in order:
                if prod_id != consumer_id:
                    edges.append(
                        DependencyEdge(
                            source=prod_id,
                            target=consumer_id,
                            edge_type=EdgeType.UNKNOWN_UNRESOLVED,
                            provenance=f"reflection_conservative:{consumer_id}",
                            activation=ActivationCondition.CONSERVATIVE_UNKNOWN,
                            symbol="*reflection*",
                        )
                    )
        for usym in eff.unresolved_references:
            unresolved_diags.append(f"Unresolved symbol '{usym}' in {consumer_id}")
            edges.append(
                DependencyEdge(
                    source=consumer_id,
                    target=consumer_id,
                    edge_type=EdgeType.UNKNOWN_UNRESOLVED,
                    provenance=f"unresolved_symbol:{usym} in {consumer_id}",
                    activation=ActivationCondition.CONSERVATIVE_UNKNOWN,
                    symbol=usym,
                )
            )

    pdg = ProgramDependenceGraph(
        domain="python",
        source_text=source,
        units=units,
        unit_order=order,
        edges=edges,
        unresolved_diagnostics=unresolved_diags,
    )
    return _finalize_graph_sccs_and_transitivity(pdg)


_CTE_HEADER_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", re.IGNORECASE)
_SQL_ALIAS_RE = re.compile(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", re.IGNORECASE)


def _extract_sql_select_columns(sql_fragment: str) -> Tuple[Tuple[str, ...], bool]:
    m = re.search(r"\bSELECT\b(.*?)\bFROM\b", sql_fragment, re.IGNORECASE | re.DOTALL)
    has_star = bool(re.search(r"\bSELECT\s+(?:DISTINCT\s+)?(?:\w+\.)?\*", sql_fragment, re.IGNORECASE))
    cols: Set[str] = set(_SQL_ALIAS_RE.findall(sql_fragment))
    if m:
        select_clause = m.group(1)
        depth = 0
        curr: List[str] = []
        items: List[str] = []
        for ch in select_clause:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            if ch == "," and depth == 0:
                items.append("".join(curr).strip())
                curr = []
            else:
                curr.append(ch)
        if curr:
            items.append("".join(curr).strip())
        for item in items:
            if not item or "*" in item:
                continue
            as_m = re.search(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*$", item, re.IGNORECASE)
            if as_m:
                cols.add(as_m.group(1))
            else:
                bare_m = re.search(r"(?:\b\w+\.)?([a-zA-Z_][a-zA-Z0-9_]*)\s*$", item)
                if bare_m and bare_m.group(1).upper() not in {"END", "NULL", "ASC", "DESC"}:
                    cols.add(bare_m.group(1))
    return tuple(sorted(cols)), has_star


def extract_sql_pdg(source: str) -> ProgramDependenceGraph:
    units: Dict[str, ArtifactUnit] = {}
    order: List[str] = []
    edges: List[DependencyEdge] = []
    unresolved_diags: List[str] = []
    unit_has_star: Dict[str, bool] = {}

    pos = 0
    n = len(source)
    with_match = re.search(r"\bWITH\s+(?:RECURSIVE\s+)?", source, re.IGNORECASE)
    is_recursive = bool(with_match and "recursive" in with_match.group(0).lower())
    last_cte_end = 0

    if with_match:
        pos = with_match.end()
        while pos < n:
            m = _CTE_HEADER_RE.search(source, pos)
            if not m:
                break
            cte_name = m.group(1)
            inter = source[pos : m.start()].strip(" ,\n\t")
            if inter and re.match(r"^SELECT\b", inter, re.IGNORECASE):
                break
            unit_start = m.start()
            open_paren = m.end() - 1
            depth = 0
            idx = open_paren
            in_str = False
            while idx < n:
                ch = source[idx]
                if ch == "'" and (idx == 0 or source[idx - 1] != "\\"):
                    in_str = not in_str
                elif not in_str:
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            idx += 1
                            break
                idx += 1
            unit_end = idx
            cte_body = source[unit_start:unit_end]
            inner_sql = source[open_paren + 1 : max(open_paren + 1, unit_end - 1)]
            proj_cols, has_star = _extract_sql_select_columns(inner_sql)
            unit_has_star[cte_name] = has_star
            tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", inner_sql))
            if not is_recursive:
                tokens.discard(cte_name)

            eff = UnitEffectSummary(unresolved_references=("SELECT_*",) if has_star else ())
            units[cte_name] = ArtifactUnit(
                unit_id=cte_name,
                domain="sql",
                unit_kind="cte",
                start_char=unit_start,
                end_char=unit_end,
                source_text=cte_body,
                signature_repr=f"{cte_name}({','.join(proj_cols)}{',*' if has_star else ''})",
                return_type_repr="relation",
                param_names=proj_cols,
                required_arity=len(proj_cols),
                default_arity=0,
                exported_symbols=(cte_name,) + proj_cols,
                referenced_symbols=tuple(sorted(tokens)),
                token_estimate=_estimate_tokens(cte_body),
                risk_weight=1.8 if has_star else 1.0,
                effects=eff,
            )
            order.append(cte_name)
            last_cte_end = unit_end
            pos = unit_end
            while pos < n and source[pos] in " \t\r\n":
                pos += 1
            if pos < n and source[pos] == ",":
                pos += 1
            else:
                break

    sel_match = re.search(r"\bSELECT\b", source[last_cte_end:], re.IGNORECASE)
    if sel_match:
        f_start = last_cte_end + sel_match.start()
        f_end = len(source)
        f_src = source[f_start:f_end]
        proj_cols, has_star = _extract_sql_select_columns(f_src)
        uid = "final_select"
        unit_has_star[uid] = has_star
        tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", f_src))
        eff = UnitEffectSummary(unresolved_references=("SELECT_*",) if has_star else ())
        units[uid] = ArtifactUnit(
            unit_id=uid,
            domain="sql",
            unit_kind="select",
            start_char=f_start,
            end_char=f_end,
            source_text=f_src,
            signature_repr=f"final_select({','.join(proj_cols)}{',*' if has_star else ''})",
            return_type_repr="relation",
            param_names=proj_cols,
            required_arity=len(proj_cols),
            default_arity=0,
            exported_symbols=(uid,) + proj_cols,
            referenced_symbols=tuple(sorted(tokens)),
            token_estimate=_estimate_tokens(f_src),
            risk_weight=1.8 if has_star else 1.2,
            effects=eff,
        )
        order.append(uid)

    known_ctes = set(order) - {"final_select"}
    for consumer_id, unit in units.items():
        ref_lower = {t.lower() for t in unit.referenced_symbols}
        for prod in known_ctes:
            if prod.lower() in ref_lower:
                if prod == consumer_id and is_recursive:
                    edges.append(
                        DependencyEdge(
                            source=prod,
                            target=consumer_id,
                            edge_type=EdgeType.CYCLIC,
                            provenance=f"recursive_cte:{prod}",
                            activation=ActivationCondition.ON_SCHEMA_COLUMN_CHANGE,
                            symbol=prod,
                        )
                    )
                    continue
                if prod == consumer_id:
                    continue
                edges.append(
                    DependencyEdge(
                        source=prod,
                        target=consumer_id,
                        edge_type=EdgeType.INTERFACE_SIGNATURE,
                        provenance=f"sql_from_join:{consumer_id}<-{prod}",
                        activation=ActivationCondition.ON_SCHEMA_COLUMN_CHANGE,
                        symbol=prod,
                    )
                )
                edges.append(
                    DependencyEdge(
                        source=prod,
                        target=consumer_id,
                        edge_type=EdgeType.DATA_FLOW,
                        provenance=f"sql_tuple_flow:{prod}->{consumer_id}",
                        activation=ActivationCondition.ALWAYS,
                        symbol=prod,
                        is_mandatory_on_activation=False,
                    )
                )
                prod_cols = units[prod].param_names
                matched_col = False
                for col in prod_cols:
                    if col.lower() in ref_lower:
                        matched_col = True
                        edges.append(
                            DependencyEdge(
                                source=prod,
                                target=consumer_id,
                                edge_type=EdgeType.SQL_COLUMN_LINEAGE,
                                provenance=f"column_ref:{consumer_id} uses {prod}.{col}",
                                activation=ActivationCondition.ON_SCHEMA_COLUMN_CHANGE,
                                symbol=col,
                            )
                        )
                if unit_has_star.get(consumer_id, False) or not matched_col:
                    if unit_has_star.get(consumer_id, False):
                        unresolved_diags.append(f"Wildcard SELECT * in {consumer_id} over {prod}")
                        edges.append(
                            DependencyEdge(
                                source=prod,
                                target=consumer_id,
                                edge_type=EdgeType.UNKNOWN_UNRESOLVED,
                                provenance=f"wildcard_projection:{consumer_id}<-{prod}.*",
                                activation=ActivationCondition.CONSERVATIVE_UNKNOWN,
                                symbol="*",
                            )
                        )

    pdg = ProgramDependenceGraph(
        domain="sql",
        source_text=source,
        units=units,
        unit_order=order,
        edges=edges,
        unresolved_diagnostics=unresolved_diags,
    )
    return _finalize_graph_sccs_and_transitivity(pdg)


_IAC_TOP_BLOCK_RE = re.compile(
    r'(?:(resource)\s+"([a-zA-Z0-9_]+)"\s+"([a-zA-Z0-9_]+)"|(variable|output)\s+"([a-zA-Z0-9_]+)"|(locals))\s*\{'
)
_IAC_REF_RE = re.compile(r"\$\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)(?:\.([a-zA-Z0-9_]+))?\}")
_IAC_BARE_REF_RE = re.compile(r"\b(var|local|aws_[a-zA-Z0-9_]+|google_[a-zA-Z0-9_]+|azurerm_[a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)(?:\.([a-zA-Z0-9_]+))?")


def extract_iac_pdg(source: str) -> ProgramDependenceGraph:
    units: Dict[str, ArtifactUnit] = {}
    order: List[str] = []
    edges: List[DependencyEdge] = []
    unresolved_diags: List[str] = []

    pos = 0
    n = len(source)
    raw_refs_map: Dict[str, List[Tuple[str, str, str]]] = {}

    while pos < n:
        m = _IAC_TOP_BLOCK_RE.search(source, pos)
        if not m:
            break
        if m.group(1) == "resource":
            uid = f"{m.group(2)}.{m.group(3)}"
            u_kind = "resource"
        elif m.group(4) in ("variable", "output"):
            prefix = "var" if m.group(4) == "variable" else "output"
            uid = f"{prefix}.{m.group(5)}"
            u_kind = m.group(4)
        else:
            uid = "local.locals"
            u_kind = "variable"

        b_start = m.start()
        brace_open = m.end() - 1
        depth = 0
        idx = brace_open
        in_str = False
        while idx < n:
            ch = source[idx]
            if ch == '"' and (idx == 0 or source[idx - 1] != "\\"):
                in_str = not in_str
            elif not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        idx += 1
                        break
            idx += 1
        b_end = idx
        block_src = source[b_start:b_end]
        inner = source[brace_open + 1 : max(brace_open + 1, b_end - 1)]
        keys = sorted(set(re.findall(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=", inner, re.MULTILINE)))

        triples = list(_IAC_REF_RE.findall(inner)) + list(_IAC_BARE_REF_RE.findall(inner))
        raw_refs_map[uid] = triples
        ref_units: Set[str] = set()
        for p1, p2, _p3 in triples:
            if p1 in ("var", "output"):
                ref_units.add(f"{p1}.{p2}")
            elif p1 == "local":
                ref_units.add("local.locals")
            else:
                ref_units.add(f"{p1}.{p2}")
        ref_units.discard(uid)

        is_security_critical = any(k in uid for k in ("kms", "security_group", "iam", "audit", "firewall"))
        units[uid] = ArtifactUnit(
            unit_id=uid,
            domain="iac",
            unit_kind=u_kind,
            start_char=b_start,
            end_char=b_end,
            source_text=block_src,
            signature_repr=f"{uid}[{','.join(keys)}]",
            return_type_repr=u_kind,
            param_names=tuple(keys),
            required_arity=len(keys),
            default_arity=0,
            exported_symbols=(uid,) + tuple(f"{uid}.{k}" for k in keys),
            referenced_symbols=tuple(sorted(ref_units)),
            token_estimate=_estimate_tokens(block_src),
            risk_weight=2.4 if is_security_critical else 1.1,
        )
        order.append(uid)
        pos = b_end

    known = set(order)
    for consumer_id, triples in raw_refs_map.items():
        for p1, p2, p3 in triples:
            prod_id = "local.locals" if p1 == "local" else f"{p1}.{p2}"
            if prod_id == consumer_id:
                continue
            if prod_id in known:
                etype = EdgeType.CONFIG_REFERENCE if p1 in ("var", "local") else EdgeType.IAC_RESOURCE_DEP
                edges.append(
                    DependencyEdge(
                        source=prod_id,
                        target=consumer_id,
                        edge_type=etype,
                        provenance=f"iac_ref:{consumer_id}<-{prod_id}.{p3 or '*'}",
                        activation=(
                            ActivationCondition.ON_CONFIG_KEY_CHANGE
                            if etype == EdgeType.CONFIG_REFERENCE
                            else ActivationCondition.ON_SIGNATURE_CHANGE
                        ),
                        symbol=p3 or p2,
                    )
                )
                edges.append(
                    DependencyEdge(
                        source=prod_id,
                        target=consumer_id,
                        edge_type=EdgeType.INTERFACE_SIGNATURE,
                        provenance=f"iac_attr_bind:{consumer_id}<-{prod_id}.{p3 or '*'}",
                        activation=ActivationCondition.ON_SIGNATURE_CHANGE,
                        symbol=p3 or p2,
                    )
                )
            else:
                unresolved_diags.append(f"External/unresolved IaC reference {prod_id} in {consumer_id}")
                edges.append(
                    DependencyEdge(
                        source=consumer_id,
                        target=consumer_id,
                        edge_type=EdgeType.UNKNOWN_UNRESOLVED,
                        provenance=f"unresolved_iac:{prod_id} in {consumer_id}",
                        activation=ActivationCondition.CONSERVATIVE_UNKNOWN,
                        symbol=prod_id,
                    )
                )

    pdg = ProgramDependenceGraph(
        domain="iac",
        source_text=source,
        units=units,
        unit_order=order,
        edges=edges,
        unresolved_diagnostics=unresolved_diags,
    )
    return _finalize_graph_sccs_and_transitivity(pdg)


def extract_pdg(source: str, domain: str) -> ProgramDependenceGraph:
    if domain == "python":
        return extract_python_pdg(source)
    if domain == "sql":
        return extract_sql_pdg(source)
    if domain == "iac":
        return extract_iac_pdg(source)
    raise ValueError(f"Unsupported artifact domain: {domain}")
