"""Provenance-carrying dependencies for declared artifact-level fragments.

Edges point from producer to consumer. Unknown dependencies are retained rather
than omitted. This extractor is not a complete Python/SQL/Terraform semantics.
"""
from __future__ import annotations
import ast
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Set, Tuple

@dataclass(frozen=True)
class ArtifactUnit:
    unit_id: str
    domain: str
    start_char: int
    end_char: int
    source_text: str
    signature_repr: str
    exported_symbols: Tuple[str, ...]
    referenced_symbols: Tuple[str, ...]

@dataclass(frozen=True)
class DependencyEdge:
    edge_id: str
    source: str
    target: str
    kind: str
    provenance: str
    activation_condition: str = 'always'
    mandatory: bool = True
    resolved: bool = True
    confidence: float = 1.0
    def __post_init__(self):
        kinds = {'control', 'data_flow', 'function_call', 'interface', 'type', 'shared_state',
                 'configuration', 'sql_column_lineage', 'infrastructure_resource', 'transitive', 'unknown'}
        if self.kind not in kinds or not all(isinstance(v, str) and v for v in
                (self.edge_id, self.source, self.target, self.provenance, self.activation_condition)):
            raise ValueError('Dependency edges require a recognized type, identifiers, provenance and activation condition')
        if type(self.mandatory) is not bool or type(self.resolved) is not bool:
            raise ValueError('Dependency resolution and obligation flags must be booleans')
        if type(self.confidence) not in (int, float) or not 0 <= self.confidence <= 1:
            raise ValueError('Dependency confidence must be finite and between zero and one')
    def to_dict(self):
        return asdict(self)

@dataclass
class ProgramDependenceGraph:
    domain: str
    source_text: str
    units: Dict[str, ArtifactUnit]
    unit_order: List[str]
    sig_edges: Dict[str, Set[str]] = field(default_factory=dict)
    data_edges: Dict[str, Set[str]] = field(default_factory=dict)
    edges: List[DependencyEdge] = field(default_factory=list)
    assumptions: Tuple[str, ...] = ()
    _edge_ids: set = field(default_factory=set, repr=False)

    def __post_init__(self):
        self._edge_ids = {e.edge_id for e in self.edges}
        if not self.edges:
            for kind, mapping in (('interface', dict(self.sig_edges)), ('data_flow', dict(self.data_edges))):
                for source, targets in sorted(mapping.items()):
                    for target in sorted(targets):
                        self.add_edge(source, target, kind, 'caller-supplied graph')

    def add_edge(self, source, target, kind, provenance, activation_condition='always',
                 mandatory=True, resolved=True, confidence=1.0):
        if target not in self.units or (resolved and source not in self.units):
            raise ValueError('Dependency endpoint is not an artifact unit')
        values = [source, target, kind, provenance, activation_condition, mandatory, resolved, confidence]
        edge_id = hashlib.sha256(json.dumps(values, separators=(',', ':')).encode()).hexdigest()[:24]
        edge = DependencyEdge(edge_id, *values)
        if edge_id not in self._edge_ids:
            self.edges.append(edge); self._edge_ids.add(edge_id)
        if resolved:
            self.data_edges.setdefault(source, set()).add(target)
            if kind in {'function_call', 'interface', 'sql_column_lineage', 'infrastructure_resource', 'configuration'}:
                self.sig_edges.setdefault(source, set()).add(target)
        return edge

    def unresolved(self, target, symbol, reason):
        return self.add_edge('?external:' + symbol, target, 'unknown', reason, resolved=False, confidence=0.0)

    @property
    def unresolved_dependencies(self):
        return tuple(e for e in self.edges if not e.resolved)

    @property
    def complete_for_fragment(self):
        return bool(self.units) and not self.unresolved_dependencies

    def dependents_of(self, unit_id):
        return set(self.sig_edges.get(unit_id, set()))

    def reachable_from(self, seeds):
        if not set(seeds) <= self.units.keys(): raise ValueError('Unknown seed unit')
        visited, frontier = set(seeds), list(sorted(seeds))
        adjacency = {u: set() for u in self.units}
        for edge in self.edges:
            if edge.resolved: adjacency[edge.source].add(edge.target)
        while frontier:
            for nxt in sorted(adjacency[frontier.pop()]):
                if nxt not in visited:
                    visited.add(nxt); frontier.append(nxt)
        return visited

    def strongly_connected_components(self):
        """Iterative Kosaraju, including arbitrarily deep finite chains."""
        adjacency, reverse = ({u: set() for u in self.units} for _ in range(2))
        for e in self.edges:
            if e.resolved:
                adjacency[e.source].add(e.target); reverse[e.target].add(e.source)
        seen, order = set(), []
        for root in sorted(self.units):
            if root in seen: continue
            stack = [(root, False)]
            while stack:
                node, expanded = stack.pop()
                if expanded: order.append(node)
                elif node not in seen:
                    seen.add(node); stack.append((node, True))
                    stack.extend((v, False) for v in sorted(adjacency[node], reverse=True) if v not in seen)
        seen, components = set(), []
        for root in reversed(order):
            if root in seen: continue
            component, stack = set(), [root]
            while stack:
                node = stack.pop()
                if node in seen: continue
                seen.add(node); component.add(node); stack.extend(reverse[node] - seen)
            components.append(tuple(sorted(component)))
        return tuple(sorted(components))

    def to_dict(self):
        return {'schema_version': 2, 'domain': self.domain,
                'source_sha256': hashlib.sha256(self.source_text.encode()).hexdigest(),
                'unit_order': list(self.unit_order),
                'units': {k: asdict(v) for k, v in sorted(self.units.items())},
                'edges': [e.to_dict() for e in sorted(self.edges, key=lambda e: e.edge_id)],
                'assumptions': list(self.assumptions), 'complete_for_fragment': self.complete_for_fragment}

    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()

def _line_offsets(text):
    return [0] + [i + 1 for i, ch in enumerate(text) if ch == '\n']

def _signature(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        value = f"{node.name}({','.join(a.arg for a in args.args)};defaults={len(args.defaults)})"
        if args.posonlyargs: value += ';posonly=' + ','.join(a.arg for a in args.posonlyargs)
        if args.kwonlyargs:
            value += ';kwonly=' + ','.join(a.arg for a in args.kwonlyargs)
            value += ';kwrequired=' + ','.join(a.arg for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is None)
        if args.vararg: value += ';vararg=' + args.vararg.arg
        if args.kwarg: value += ';kwarg=' + args.kwarg.arg
        if args.defaults or any(d is not None for d in args.kw_defaults):
            value += ';default_exprs=' + json.dumps(
                [ast.dump(d, include_attributes=False) if d is not None else None
                 for d in args.defaults + args.kw_defaults], separators=(',', ':'))
        annotations = [(a.arg, ast.dump(a.annotation, include_attributes=False))
                       for a in args.posonlyargs + args.args + args.kwonlyargs if a.annotation]
        if node.returns: annotations.append(('return', ast.dump(node.returns, include_attributes=False)))
        if annotations: value += ';annotations=' + json.dumps(annotations, separators=(',', ':'))
        keys = {k.value for sub in ast.walk(node) if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict)
                for k in sub.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
        if keys: value += '->{' + ','.join(sorted(keys)) + '}'
        return value
    if isinstance(node, ast.ClassDef): return 'class:' + node.name + ';bases=' + ','.join(ast.dump(b, include_attributes=False) for b in node.bases)
    return 'state:' + ','.join(sorted(n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)))

def extract_python_pdg(source):
    from .effect_analysis import analyze_python_unit
    tree, offsets = ast.parse(source), _line_offsets(source)
    # ast.parse alone accepts invalid nonlocal/global declarations and return at
    # module scope. Compile validates scope rules without executing the artifact.
    compile(tree, '<scopelock-dependency>', 'exec')
    units, nodes, exports, imports = {}, {}, {}, set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.update(a.asname or (a.name.split('.')[0] if isinstance(node, ast.Import) else a.name) for a in node.names)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = sorted({n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)})
            if not names: continue
        else: continue
        uid = names[0] if len(names) == 1 else '@state:' + str(node.lineno)
        if any(name in exports for name in names): raise ValueError('Duplicate top-level declaration is unsupported: ' + uid)
        start_line = min([node.lineno] + [n.lineno for n in getattr(node, 'decorator_list', [])]) - 1
        start, end = offsets[start_line], offsets[node.end_lineno] if node.end_lineno < len(offsets) else len(source)
        refs = tuple(sorted({n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}))
        units[uid] = ArtifactUnit(uid, 'python', start, end, source[start:end], _signature(node), tuple(names), refs)
        nodes[uid] = node; exports.update({name: uid for name in names})
    ordered_units = list(units.values())
    if any(a.end_char > b.start_char for a, b in zip(ordered_units, ordered_units[1:])):
        raise ValueError('Overlapping same-line structural declarations are unsupported')
    graph = ProgramDependenceGraph('python', source, units, list(units), assumptions=(
        'Artifact-unit granularity; no external-module body analysis',
        'Reflection, dynamic dispatch and alias mutation are unresolved'))
    effects = {}
    for uid, node in nodes.items():
        effect = analyze_python_unit(node, set(exports), imports); effects[uid] = effect
        for ref in effect.reads:
            if ref in exports: graph.add_edge(exports[ref], uid, 'data_flow', f'Python Name load {ref} in {uid}', 'effect_changed:' + exports[ref])
        for ref in effect.calls:
            if ref in exports:
                graph.add_edge(exports[ref], uid, 'function_call', f'Python direct call {ref} in {uid}', 'effect_changed:' + exports[ref])
                graph.add_edge(exports[ref], uid, 'interface', f'Python call signature {ref} in {uid}', 'interface_changed:' + exports[ref])
        for ref in effect.control_reads:
            if ref in exports: graph.add_edge(exports[ref], uid, 'control', f'Python conditional test reads {ref} in {uid}', 'effect_changed:' + exports[ref])
        for ref in effect.type_reads:
            if ref in exports: graph.add_edge(exports[ref], uid, 'type', f'Python annotation/base refers to {ref} in {uid}', 'type_changed:' + exports[ref])
        for ref in effect.shared_reads | effect.shared_writes:
            if ref in exports and not isinstance(nodes[exports[ref]], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                graph.add_edge(exports[ref], uid, 'shared_state', f'Module state {ref} accessed by {uid}', 'state_changed:' + ref)
        for issue in effect.unknown: graph.unresolved(uid, issue['symbol'], issue['reason'])
    for writer, effect in effects.items():
        if not effect.shared_writes: continue
        for reader, read_effect in effects.items():
            for symbol in effect.shared_writes & read_effect.shared_reads:
                graph.add_edge(writer, reader, 'shared_state', f'{writer} writes {symbol}; {reader} reads {symbol}', 'effect_changed:' + writer)
    excluded = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom)
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for uid in units:
                graph.unresolved(uid, 'import:' + str(node.lineno), 'Import-time effects and external module state are not modeled')
        if not isinstance(node, excluded) and not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            for uid in units: graph.unresolved(uid, 'module_statement:' + str(node.lineno), 'Executable module statement is outside the extracted fragment')
    return graph

def _masked(text, domain):
    """Blank comments and strings while retaining offsets and newlines."""
    out, i, quote = list(text), 0, None
    while i < len(text):
        if quote:
            if text[i] != '\n': out[i] = ' '
            if text[i] == '\\' and domain == 'iac' and i + 1 < len(text):
                if text[i + 1] != '\n': out[i + 1] = ' '
                i += 2; continue
            if text[i] == quote:
                if domain == 'sql' and i + 1 < len(text) and text[i + 1] == quote:
                    out[i + 1] = ' '; i += 2; continue
                quote = None
            i += 1; continue
        if text[i] in "'\"": quote = text[i]; out[i] = ' '; i += 1; continue
        if text.startswith('/*', i):
            end = text.find('*/', i + 2)
            if end < 0: raise ValueError('Unclosed block comment')
            for j in range(i, end + 2):
                if text[j] != '\n': out[j] = ' '
            i = end + 2; continue
        if text.startswith('--' if domain == 'sql' else '//', i) or (domain == 'iac' and text[i] == '#'):
            end = text.find('\n', i); end = len(text) if end < 0 else end
            for j in range(i, end): out[j] = ' '
            i = end; continue
        i += 1
    if quote: raise ValueError('Unclosed string literal')
    return ''.join(out)

def _closing(mask, start, opener, closer):
    depth = 0
    for i in range(start, len(mask)):
        if mask[i] == opener: depth += 1
        elif mask[i] == closer:
            depth -= 1
            if depth == 0: return i + 1
    raise ValueError('Unclosed structural delimiter')

def _sql_columns(mask):
    match = re.search(r'\bSELECT\b(.*?)\bFROM\b', mask, re.I | re.S)
    projection = match.group(1) if match else re.sub(r'^\s*SELECT\s+', '', mask, flags=re.I)
    aliases = re.findall(r'\bAS\s+([A-Za-z_]\w*)', projection, re.I)
    for piece in projection.split(','):
        if re.fullmatch(r'\s*(?:[A-Za-z_]\w*\.)?[A-Za-z_]\w*\s*', piece): aliases.append(piece.strip().split('.')[-1])
    return tuple(sorted(set(aliases)))

def extract_sql_pdg(source, external_relations=()):
    mask, units, position = _masked(source, 'sql'), {}, 0
    with_match = re.match(r'\s*WITH\s+', mask, re.I)
    if with_match:
        position = with_match.end()
        while True:
            header = re.match(r'\s*([A-Za-z_]\w*)\s+AS\s*\(', mask[position:], re.I)
            if not header: raise ValueError('Unsupported or malformed CTE header')
            uid = header.group(1)
            if uid.lower() in {x.lower() for x in units} or uid == 'final_select': raise ValueError('Duplicate/reserved SQL unit')
            start, opening = position + header.start(1), position + header.end() - 1
            end = _closing(mask, opening, '(', ')'); body_mask = mask[opening + 1:end - 1]
            cols, refs = _sql_columns(body_mask), tuple(sorted(set(re.findall(r'[A-Za-z_]\w*', body_mask))))
            units[uid] = ArtifactUnit(uid, 'sql', start, end, source[start:end], f"{uid}({','.join(cols)})", (uid,) + cols, refs)
            position = end; comma = re.match(r'\s*,', mask[position:])
            if not comma: break
            position += comma.end()
    match = re.match(r'\s*SELECT\b', mask[position:], re.I)
    if not match: raise ValueError('Only SELECT with optional non-recursive CTEs is supported')
    start = position + match.end() - len('SELECT'); cols = _sql_columns(mask[start:])
    units['final_select'] = ArtifactUnit('final_select', 'sql', start, len(source), source[start:],
        'final_select(' + ','.join(cols) + ')', ('final_select',) + cols, tuple(sorted(set(re.findall(r'[A-Za-z_]\w*', mask[start:])))))
    graph = ProgramDependenceGraph('sql', source, units, list(units), assumptions=(
        'Non-recursive SELECT/CTE fragment; unquoted case-insensitive identifiers',
        'External relation schemas and contents require declared contracts'))
    known, external = {u.lower(): u for u in units if u != 'final_select'}, {str(x).lower() for x in external_relations}
    for uid, unit in units.items():
        body = _masked(unit.source_text, 'sql')
        if '"' in unit.source_text or re.search(r';\s*\S', body):
            graph.unresolved(uid, 'sql_quoted_or_multiple', 'Quoted identifiers or multiple statements need a richer SQL parser')
        for ref in re.findall(r'\b(?:FROM|JOIN)\s+([A-Za-z_]\w*)', body, re.I):
            if ref.lower() in known:
                producer = known[ref.lower()]
                graph.add_edge(producer, uid, 'sql_column_lineage', f'SQL relation {ref}; output schema {units[producer].exported_symbols[1:]}', 'schema_or_result_changed:' + producer)
            elif ref.lower() not in external: graph.unresolved(uid, 'relation:' + ref, 'External relation has no declared schema/input contract')
        for relation, column in re.findall(r'\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)', body):
            if relation.lower() in known:
                graph.add_edge(known[relation.lower()], uid, 'sql_column_lineage', f'SQL column {relation}.{column}', 'column_changed:' + relation + '.' + column)
        if re.search(r'\b(UNION|INTERSECT|EXCEPT|WINDOW|OVER|WITH\s+RECURSIVE)\b|\bFROM\s*\(', body, re.I):
            graph.unresolved(uid, 'sql_construct', 'Set operations, windows, recursion and nested FROM need richer lineage')
        if re.search(r'\bSELECT\s+(?:DISTINCT\s+)?(?:\w+\.)?\*', body, re.I):
            graph.unresolved(uid, 'wildcard_projection', 'Wildcard lineage requires declared schema expansion')
        if re.search(r'\bFROM\b[^;]*,', body, re.I):
            graph.unresolved(uid, 'implicit_join', 'Comma joins require explicit relation/column resolution')
    for component in graph.strongly_connected_components():
        if len(component) > 1 or any(e.resolved and e.source == e.target == component[0] for e in graph.edges):
            for uid in component:
                graph.unresolved(uid, 'recursive_sql_dependency', 'Recursive/cyclic CTE semantics are outside the declared SQL fragment')
    return graph

def extract_iac_pdg(source, external_references=()):
    mask, units, position = _masked(source, 'iac'), {}, 0
    header = re.compile(r'\bresource\s+"([A-Za-z_]\w*)"\s+"([A-Za-z_]\w*)"\s*\{')
    for match in header.finditer(source):
        if match.start() < position or mask[match.start():match.start() + 8] != 'resource': continue
        uid = match.group(1) + '.' + match.group(2)
        if uid in units: raise ValueError('Duplicate infrastructure resource: ' + uid)
        end = _closing(mask, match.end() - 1, '{', '}'); body = source[match.end():end - 1]
        keys = tuple(sorted(set(re.findall(r'^\s*([A-Za-z_]\w*)\s*=', _masked(body, 'iac'), re.M))))
        refs = tuple(sorted(set(a + '.' + b for a, b in re.findall(r'\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b', body))))
        units[uid] = ArtifactUnit(uid, 'iac', match.start(), end, source[match.start():end],
            uid + '[' + ','.join(keys) + ']', (uid,) + tuple(uid + '.' + k for k in keys), refs)
        position = end
    if not units: raise ValueError('No supported resource blocks')
    graph = ProgramDependenceGraph('iac', source, units, list(units), assumptions=(
        'Terraform resource/reference syntax; provider behavior is not modeled',
        'Variables, modules and data sources require declared external contracts'))
    external = set(external_references)
    for uid, unit in units.items():
        for ref in unit.referenced_symbols:
            if ref in units:
                graph.add_edge(ref, uid, 'infrastructure_resource', 'HCL resource reference ' + ref, 'resource_changed:' + ref)
                graph.add_edge(ref, uid, 'configuration', 'HCL value depends on ' + ref, 'attributes_changed:' + ref)
            elif ref not in external: graph.unresolved(uid, ref, 'Unresolved resource/module/data reference')
        for namespace, symbol in re.findall(r'\b(var|local|module|data)\.([A-Za-z_]\w*)', unit.source_text):
            reference = namespace + '.' + symbol
            if reference not in external: graph.unresolved(uid, reference, 'Configuration reference has no declared external contract')
        if '<<' in unit.source_text or re.search(r'\b(dynamic|for_each|provisioner|count|for)\b', _masked(unit.source_text, 'iac')):
            graph.unresolved(uid, 'hcl_dynamic', 'Dynamic blocks, provisioners, heredocs and resource iteration are unsupported')
        if re.search(r'\b[A-Za-z_]\w*\s*\(', unit.source_text):
            graph.unresolved(uid, 'hcl_function', 'HCL function calls require a declared effect/evaluation contract')
    covered = list(mask)
    for unit in units.values(): covered[unit.start_char:unit.end_char] = ' ' * (unit.end_char - unit.start_char)
    if ''.join(covered).strip():
        for uid in units: graph.unresolved(uid, 'outside_resource_blocks', 'Non-resource configuration is outside extracted units')
    return graph

def extract_pdg(source, domain, context=None):
    context = context or {}
    if domain == 'python': return extract_python_pdg(source)
    if domain == 'sql': return extract_sql_pdg(source, context.get('external_relations', ()))
    if domain == 'iac': return extract_iac_pdg(source, context.get('external_references', ()))
    raise ValueError('Unsupported artifact domain: ' + domain)
