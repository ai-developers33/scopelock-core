"""Typed Multi-Grammar Program Dependence Graph (PDG) extraction for Python, SQL CTEs, and Cloud IaC."""

from __future__ import annotations
import ast
import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


@dataclass(frozen=True)
class ArtifactUnit:
    """A top-level syntactic declaration unit u in V."""
    unit_id: str
    domain: str  # 'python' | 'sql' | 'iac'
    start_char: int
    end_char: int
    source_text: str
    signature_repr: str
    exported_symbols: Tuple[str, ...]
    referenced_symbols: Tuple[str, ...]


@dataclass
class ProgramDependenceGraph:
    """Typed Artifact Dependence Graph G_PDG = (V, E_sig, E_data)."""
    domain: str
    source_text: str
    units: Dict[str, ArtifactUnit]
    unit_order: List[str]
    # Directed edges (u -> v): modifying u's signature/interface impacts dependent consumer v
    sig_edges: Dict[str, Set[str]] = field(default_factory=dict)
    # Directed data/symbol edges (u -> v)
    data_edges: Dict[str, Set[str]] = field(default_factory=dict)

    def dependents_of(self, unit_id: str) -> Set[str]:
        return set(self.sig_edges.get(unit_id, set()))

    def reachable_from(self, seeds: Set[str]) -> Set[str]:
        visited = set(seeds)
        frontier = list(seeds)
        while frontier:
            curr = frontier.pop()
            for nxt in self.sig_edges.get(curr, set()) | self.data_edges.get(curr, set()):
                if nxt not in visited:
                    visited.add(nxt)
                    frontier.append(nxt)
        return visited


def _line_offsets(text: str) -> List[int]:
    offsets = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            offsets.append(idx + 1)
    return offsets


def extract_python_pdg(source: str) -> ProgramDependenceGraph:
    """Extract interprocedural call and signature dependence graph from Python source via ast."""
    tree = ast.parse(source)
    offsets = _line_offsets(source)
    lines = source.splitlines(keepends=True)

    units: Dict[str, ArtifactUnit] = {}
    order: List[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            uid = node.name
            if uid in units:
                raise ValueError(f"Duplicate top-level declaration is unsupported: {uid}")
            start_line = node.lineno - 1
            if node.decorator_list:
                start_line = min(d.lineno - 1 for d in node.decorator_list)
            end_line = getattr(node, "end_lineno", node.lineno)
            start_char = offsets[start_line]
            end_char = offsets[end_line] if end_line < len(offsets) else len(source)
            unit_src = "".join(lines[start_line:end_line])

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arg_names = [a.arg for a in node.args.args]
                defaults_cnt = len(node.args.defaults)
                sig_repr = f"{uid}({','.join(arg_names)};defaults={defaults_cnt})"
                if node.args.posonlyargs:
                    sig_repr += ";posonly=" + ",".join(a.arg for a in node.args.posonlyargs)
                if node.args.kwonlyargs:
                    sig_repr += ";kwonly=" + ",".join(a.arg for a in node.args.kwonlyargs)
                    sig_repr += ";kwrequired=" + ",".join(
                        a.arg for a, default in zip(node.args.kwonlyargs, node.args.kw_defaults) if default is None)
                if node.args.vararg:
                    sig_repr += ";vararg=" + node.args.vararg.arg
                if node.args.kwarg:
                    sig_repr += ";kwarg=" + node.args.kwarg.arg
                ret_keys: List[str] = []
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                        for k in sub.value.keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                ret_keys.append(k.value)
                if ret_keys:
                    sig_repr += f"->{{{','.join(sorted(set(ret_keys)))}}}"
            else:
                sig_repr = f"class:{uid}"

            refs: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        refs.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute) and isinstance(sub.func.value, ast.Name):
                        refs.add(sub.func.value.id)
                elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    refs.add(sub.id)
            refs.discard(uid)

            units[uid] = ArtifactUnit(
                unit_id=uid,
                domain="python",
                start_char=start_char,
                end_char=end_char,
                source_text=unit_src,
                signature_repr=sig_repr,
                exported_symbols=(uid,),
                referenced_symbols=tuple(sorted(refs)),
            )
            order.append(uid)

    sig_edges: Dict[str, Set[str]] = {u: set() for u in order}
    data_edges: Dict[str, Set[str]] = {u: set() for u in order}
    known = set(order)
    for consumer_id, unit in units.items():
        for ref in unit.referenced_symbols:
            if ref in known and ref != consumer_id:
                # Producer/Callee `ref` -> Consumer/Caller `consumer_id`
                sig_edges[ref].add(consumer_id)
                data_edges[ref].add(consumer_id)

    return ProgramDependenceGraph(
        domain="python",
        source_text=source,
        units=units,
        unit_order=order,
        sig_edges=sig_edges,
        data_edges=data_edges,
    )


_CTE_HEADER_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\(", re.IGNORECASE)
_SQL_ALIAS_RE = re.compile(r"\bAS\s+([a-zA-Z_][a-zA-Z0-9_]*)\b", re.IGNORECASE)


def extract_sql_pdg(source: str) -> ProgramDependenceGraph:
    """Extract relational CTE lineage and projected-column dependence graph from multi-CTE SQL."""
    units: Dict[str, ArtifactUnit] = {}
    order: List[str] = []

    pos = 0
    n = len(source)
    # Locate WITH keyword if present
    with_match = re.search(r"\bWITH\b", source, re.IGNORECASE)
    last_cte_end = 0
    if with_match:
        pos = with_match.end()
        while pos < n:
            m = _CTE_HEADER_RE.search(source, pos)
            if not m:
                break
            cte_name = m.group(1)
            # Ensure no top-level SELECT occurred before this match
            inter = source[pos:m.start()].strip(" ,\n\t")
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
            proj_cols = tuple(sorted(set(_SQL_ALIAS_RE.findall(inner_sql))))
            tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", inner_sql))
            tokens.discard(cte_name)

            units[cte_name] = ArtifactUnit(
                unit_id=cte_name,
                domain="sql",
                start_char=unit_start,
                end_char=unit_end,
                source_text=cte_body,
                signature_repr=f"{cte_name}({','.join(proj_cols)})",
                exported_symbols=(cte_name,) + proj_cols,
                referenced_symbols=tuple(sorted(tokens)),
            )
            order.append(cte_name)
            last_cte_end = unit_end
            pos = unit_end
            # Advance past optional comma
            while pos < n and source[pos] in " \t\r\n":
                pos += 1
            if pos < n and source[pos] == ",":
                pos += 1
            else:
                break

    # Final SELECT query unit
    sel_match = re.search(r"\bSELECT\b", source[last_cte_end:], re.IGNORECASE)
    if sel_match:
        f_start = last_cte_end + sel_match.start()
        f_end = len(source)
        f_src = source[f_start:f_end]
        proj_cols = tuple(sorted(set(_SQL_ALIAS_RE.findall(f_src))))
        tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", f_src))
        uid = "final_select"
        units[uid] = ArtifactUnit(
            unit_id=uid,
            domain="sql",
            start_char=f_start,
            end_char=f_end,
            source_text=f_src,
            signature_repr=f"final_select({','.join(proj_cols)})",
            exported_symbols=(uid,) + proj_cols,
            referenced_symbols=tuple(sorted(tokens)),
        )
        order.append(uid)

    sig_edges: Dict[str, Set[str]] = {u: set() for u in order}
    data_edges: Dict[str, Set[str]] = {u: set() for u in order}
    known_ctes = set(order) - {"final_select"}
    for consumer_id, unit in units.items():
        ref_lower = {t.lower() for t in unit.referenced_symbols}
        for prod in known_ctes:
            if prod != consumer_id and prod.lower() in ref_lower:
                sig_edges[prod].add(consumer_id)
                data_edges[prod].add(consumer_id)

    return ProgramDependenceGraph(
        domain="sql",
        source_text=source,
        units=units,
        unit_order=order,
        sig_edges=sig_edges,
        data_edges=data_edges,
    )


_IAC_BLOCK_RE = re.compile(r'resource\s+"([a-zA-Z0-9_]+)"\s+"([a-zA-Z0-9_]+)"\s*\{')
_IAC_REF_RE = re.compile(r"\$\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}")


def extract_iac_pdg(source: str) -> ProgramDependenceGraph:
    """Extract cross-resource attribute reference DAG from HCL/Terraform-style infrastructure definitions."""
    units: Dict[str, ArtifactUnit] = {}
    order: List[str] = []
    pos = 0
    n = len(source)
    while pos < n:
        m = _IAC_BLOCK_RE.search(source, pos)
        if not m:
            break
        r_type, r_name = m.group(1), m.group(2)
        uid = f"{r_type}.{r_name}"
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
        refs = sorted({f"{rt}.{rn}" for rt, rn, _ in _IAC_REF_RE.findall(inner)})

        units[uid] = ArtifactUnit(
            unit_id=uid,
            domain="iac",
            start_char=b_start,
            end_char=b_end,
            source_text=block_src,
            signature_repr=f"{uid}[{','.join(keys)}]",
            exported_symbols=(uid,) + tuple(f"{uid}.{k}" for k in keys),
            referenced_symbols=tuple(refs),
        )
        order.append(uid)
        pos = b_end

    sig_edges: Dict[str, Set[str]] = {u: set() for u in order}
    data_edges: Dict[str, Set[str]] = {u: set() for u in order}
    known = set(order)
    for consumer_id, unit in units.items():
        for ref in unit.referenced_symbols:
            if ref in known and ref != consumer_id:
                sig_edges[ref].add(consumer_id)
                data_edges[ref].add(consumer_id)

    return ProgramDependenceGraph(
        domain="iac",
        source_text=source,
        units=units,
        unit_order=order,
        sig_edges=sig_edges,
        data_edges=data_edges,
    )


def extract_pdg(source: str, domain: str) -> ProgramDependenceGraph:
    if domain == "python":
        return extract_python_pdg(source)
    if domain == "sql":
        return extract_sql_pdg(source)
    if domain == "iac":
        return extract_iac_pdg(source)
    raise ValueError(f"Unsupported artifact domain: {domain}")
