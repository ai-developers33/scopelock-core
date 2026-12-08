"""Exact Python AST spans and conservative, correspondence-checked assembly.

This module proves a structural source property only. It does not prove runtime
non-interference. SQL partitioning is explicitly unsupported until a parser with
verified source spans and schema context is integrated.
"""
from __future__ import annotations

import ast
import io
import tokenize
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


class PartitionError(ValueError):
    def __init__(self, reason: str, status: str = 'VIOLATED'):
        super().__init__(reason)
        self.reason, self.status = reason, status


@dataclass(frozen=True)
class SyntacticUnit:
    unit_id: str
    kind: str
    parent_class: Optional[str]
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    indent_spaces: int
    source_text: str
    header_end_rel: int
    ast_path: tuple = ()
    node_type: str = ''
    start_byte: int = 0
    end_byte: int = 0


@dataclass
class PartitionedArtifact:
    domain: str
    source_text: str
    units: List[SyntacticUnit]
    unit_by_id: Dict[str, SyntacticUnit]
    class_insert_offsets: Dict[str, Tuple[int, int]]
    status: str = 'PASS'
    reasons: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=lambda: [
        'Stable Python declaration identities and AST structural context only; no behavioral-equivalence guarantee.',
        'Imports and other nonpartitioned statements remain frozen structural context; no code is executed.',
        'New sibling declarations, declaration renaming, appended blocks and class/method escape are unsupported.'])

    def require_supported(self):
        if self.status != 'PASS':
            raise PartitionError('; '.join(self.reasons), self.status)
        return self

    def unit_covering_position(self, line_1idx: int, column_1idx: Optional[int] = None):
        matches = [u for u in self.units if u.start_line <= line_1idx <= u.end_line]
        if column_1idx is not None:
            lines = self.source_text.splitlines(keepends=True)
            if not 1 <= line_1idx <= len(lines): return None
            # This API expects character columns, not Python AST UTF-8 offsets.
            position = sum(map(len, lines[:line_1idx - 1])) + column_1idx - 1
            matches = [u for u in matches if u.start_char <= position < u.end_char]
        # A line shared by semicolon-separated statements is ambiguous without
        # a column. Never choose a convenient unit by span size.
        return matches[0].unit_id if len(matches) == 1 else None

    def unit_covering_line(self, line_1idx: int):
        return self.unit_covering_position(line_1idx)


def _line_offsets(text: str):
    offsets = [0]
    for index, char in enumerate(text):
        if char == '\n': offsets.append(index + 1)
    return offsets


def _byte_column_to_char(lines, offsets, line_1idx, byte_column):
    if type(line_1idx) is not int or type(byte_column) is not int or not 1 <= line_1idx <= len(lines):
        raise PartitionError('AST node has missing or invalid source positions', 'UNKNOWN')
    raw = lines[line_1idx - 1].encode('utf-8')
    if not 0 <= byte_column <= len(raw):
        raise PartitionError('AST byte column is outside its source line', 'UNKNOWN')
    try:
        prefix = raw[:byte_column].decode('utf-8', errors='strict')
    except UnicodeDecodeError as exc:
        raise PartitionError('AST byte column splits a Unicode code point', 'UNKNOWN') from exc
    return offsets[line_1idx - 1] + len(prefix)


def _find_python_header_end_rel(unit_source):
    """Token-based declaration colon, including decorated and multiline headers."""
    lines = unit_source.splitlines(keepends=True)
    offsets = _line_offsets(unit_source)
    started, depth = False, 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(unit_source).readline):
            if token.type == tokenize.NAME and token.string in {'def', 'class'} and not started:
                started = True
                continue
            if not started or token.type != tokenize.OP: continue
            if token.string in '([{': depth += 1
            elif token.string in ')]}': depth -= 1
            elif token.string == ':' and depth == 0:
                return offsets[token.end[0] - 1] + token.end[1]
    except (tokenize.TokenError, IndentationError) as exc:
        raise PartitionError('Cannot tokenize a declaration boundary', 'UNKNOWN') from exc
    raise PartitionError('No supported declaration header boundary', 'UNKNOWN')


def _unsupported(source, domain, reason, status='UNKNOWN'):
    return PartitionedArtifact(domain, source, [], {}, {}, status=status, reasons=[reason])


def partition_python_artifact(source: str):
    if not isinstance(source, str):
        raise TypeError('Source must be Unicode text')
    try:
        source.encode('utf-8', errors='strict')
    except UnicodeError:
        return _unsupported(source, 'python', 'Source contains invalid Unicode scalar values')
    try:
        tree = ast.parse(source)
        compile(source, '<partition-source>', 'exec')  # Static compilation only.
    except (SyntaxError, ValueError) as exc:
        return _unsupported(source, 'python', str(exc), 'VIOLATED')
    except (RecursionError, MemoryError) as exc:
        return _unsupported(source, 'python', 'Parser resource limit: ' + type(exc).__name__)
    lines, offsets = source.splitlines(keepends=True), _line_offsets(source)
    units, counts = [], {}

    def add(node, path, base_id, kind, parent_class=None):
        start_line, end_line = node.lineno, node.end_lineno
        start = _byte_column_to_char(lines, offsets, start_line, node.col_offset)
        decorators = getattr(node, 'decorator_list', ())
        if decorators:
            first = min(decorators, key=lambda d: (d.lineno, d.col_offset))
            start_line = first.lineno
            decorator_position = _byte_column_to_char(lines, offsets, first.lineno, first.col_offset)
            # AST decorator expressions start after '@'; the marker belongs to
            # the declaration, so recover it without expanding another span.
            line_start = offsets[start_line - 1]
            marker = source.rfind('@', line_start, decorator_position + 1)
            if marker < line_start or source[line_start:marker].strip():
                raise PartitionError('Unsupported decorator source boundary', 'UNKNOWN')
            start = marker
        line_start = offsets[start_line - 1]
        leading = source[line_start:start]
        declaration = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        if declaration and not leading.strip():
            if any(character != ' ' for character in leading):
                raise PartitionError('Non-space declaration indentation is outside the pilot fragment', 'UNKNOWN')
            start = line_start  # Include method indentation, not preceding code.
        end = _byte_column_to_char(lines, offsets, end_line, node.end_col_offset)
        if not 0 <= start < end <= len(source):
            raise PartitionError('Invalid AST interval', 'UNKNOWN')
        occurrence = counts.get(base_id, 0); counts[base_id] = occurrence + 1
        uid = base_id if occurrence == 0 else f'{base_id}#{occurrence}'
        text = source[start:end]
        units.append(SyntacticUnit(uid, kind, parent_class, start, end, start_line, end_line,
            len(leading) if declaration else 0, text,
            _find_python_header_end_rel(text) if declaration else len(text), tuple(path),
            type(node).__name__, len(source[:start].encode()), len(source[:end].encode())))
        return uid

    try:
        class_counts = {}
        for index, node in enumerate(tree.body):
            path = ('body', index)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(node, path, node.name, 'function')
            elif isinstance(node, ast.ClassDef):
                occurrence = class_counts.get(node.name, 0); class_counts[node.name] = occurrence + 1
                class_id = node.name if occurrence == 0 else f'{node.name}#{occurrence}'
                methods = [(i, item) for i, item in enumerate(node.body) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if not methods:
                    add(node, path, class_id, 'class_header')
                else:
                    for child_index, method in methods:
                        add(method, path + ('body', child_index), f'{class_id}.{method.name}', 'method', class_id)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                target = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else getattr(node, 'target', None)
                # Complex binding patterns remain immutable context: a generic
                # statement ID cannot safely identify target renaming.
                if isinstance(target, ast.Name):
                    add(node, path, 'global:' + target.id, 'statement')
        units.sort(key=lambda u: u.start_char)
        cursor = 0
        for unit in units:
            if unit.start_char < cursor:
                raise PartitionError('Editable AST intervals overlap', 'UNKNOWN')
            cursor = unit.end_char
    except PartitionError as exc:
        return _unsupported(source, 'python', exc.reason, exc.status)
    return PartitionedArtifact('python', source, units, {u.unit_id: u for u in units}, {})


def partition_sql_artifact(source: str):
    return _unsupported(source, 'sql', 'SQL source-span partitioning is unsupported: regex boundaries cannot certify nested/quoted CTEs, dialects or schema correspondence.')


def partition_artifact(source: str, domain: str):
    if domain == 'python': return partition_python_artifact(source)
    if domain == 'sql': return partition_sql_artifact(source)
    return _unsupported(source, domain, 'Unsupported artifact domain: ' + str(domain))


def _context_dump(source, partition, editable):
    tree = ast.parse(source)
    for unit in partition.units:
        if unit.unit_id not in editable: continue
        parent = tree
        for field, index in zip(unit.ast_path[:-2:2], unit.ast_path[1:-2:2]):
            parent = getattr(parent, field)[index]
        field, index = unit.ast_path[-2:]
        getattr(parent, field)[index] = ast.Expr(value=ast.Constant(value='editable:' + unit.unit_id + ':' + unit.node_type))
    return ast.dump(tree, include_attributes=False)


def assemble_replacements(partition, replacements, *, authorized_units=None):
    """Copy frozen bytes, then validate exact node correspondence and context.

    Replacements may contain whitespace outside their own AST node, but no
    tokens belonging to sibling/protected nodes. No EOF/class append is allowed.
    """
    if not isinstance(partition, PartitionedArtifact): raise TypeError('Expected a partitioned artifact')
    partition.require_supported()
    if partition.domain != 'python': raise PartitionError('Only Python assembly is supported', 'UNKNOWN')
    original = partition_python_artifact(partition.source_text).require_supported()
    if partition.units != original.units or partition.unit_by_id != original.unit_by_id:
        raise PartitionError('Partition metadata differs from independently recomputed source spans')
    if not isinstance(replacements, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in replacements.items()):
        raise PartitionError('Replacements must map source-unit identifiers to text')
    authorized = set(replacements) if authorized_units is None else set(authorized_units)
    if not set(replacements) <= authorized <= set(original.unit_by_id):
        raise PartitionError('Replacement or authorization refers to an unauthorized/unknown source unit')
    source, cursor, pieces, mapped = original.source_text, 0, [], {}
    output_length = 0
    for unit in original.units:
        frozen = source[cursor:unit.start_char]
        pieces.append(frozen); output_length += len(frozen)
        replacement = replacements.get(unit.unit_id, unit.source_text)
        mapped[unit.unit_id] = (output_length, output_length + len(replacement))
        pieces.append(replacement); output_length += len(replacement)
        cursor = unit.end_char
    pieces.append(source[cursor:])
    edited = ''.join(pieces)
    candidate = partition_python_artifact(edited)
    if candidate.status != 'PASS':
        raise PartitionError('Assembled candidate is invalid or unsupported: ' + '; '.join(candidate.reasons), candidate.status)
    if [u.unit_id for u in candidate.units] != [u.unit_id for u in original.units]:
        raise PartitionError('A declaration was inserted, removed, renamed or moved outside its authorized hole')
    for before, after in zip(original.units, candidate.units):
        if (before.ast_path, before.parent_class, before.node_type) != (after.ast_path, after.parent_class, after.node_type):
            raise PartitionError('Declaration correspondence or enclosing structural context changed')
        start, end = mapped[before.unit_id]
        if not start <= after.start_char <= after.end_char <= end:
            raise PartitionError('An AST node or decorator crosses its declared replacement boundary')
        if edited[start:after.start_char].strip() or edited[after.end_char:end].strip():
            raise PartitionError('Replacement contains tokens outside its complete AST unit')
        if before.unit_id not in replacements and before.source_text != after.source_text:
            raise PartitionError('A protected source unit changed')
    if _context_dump(source, original, set(replacements)) != _context_dump(edited, candidate, set(replacements)):
        raise PartitionError('Protected AST semantics or surrounding declaration context changed')
    # Assembly itself copied every gap and unedited span exactly; this comparison
    # also protects callers from accidental Unicode/newline normalization.
    if not replacements and edited.encode('utf-8') != source.encode('utf-8'):
        raise PartitionError('Identity assembly changed source bytes')
    return edited


strict_splice = assemble_replacements
