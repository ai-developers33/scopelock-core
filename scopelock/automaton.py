"""Frozen-span splicing, legacy sanitization and strict V2 assembly.

Inference-time masks live in constrained_decoder.py. No cross-hole KV reuse is
claimed. V2 assembly rejects invalid output instead of truncating or repairing it.
"""

from __future__ import annotations
import ast
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
from .pdg import ProgramDependenceGraph


@dataclass(frozen=True)
class FrozenSpan:
    """Source span copied verbatim by the assembler; no logit-mask claim."""
    span_index: int
    start_char: int
    end_char: int
    verbatim_text: str


@dataclass(frozen=True)
class EditableHole:
    """Mutable typed grammar hole H_j corresponding to a contiguous or single unit in R*."""
    hole_index: int
    unit_ids: Tuple[str, ...]
    domain: str
    original_text: str
    following_anchor_prefix: str


@dataclass
class PushdownSplicePlan:
    """Alternating sequence F_0, H_1, F_1, ..., H_m, F_m covering Y_0."""
    domain: str
    frozen_spans: List[FrozenSpan]
    holes: List[EditableHole]
    total_original_chars: int
    editable_original_chars: int

    @property
    def editable_fraction(self) -> float:
        return self.editable_original_chars / max(1, self.total_original_chars)


def compile_splice_plan(pdg: ProgramDependenceGraph, editable_region: Set[str]) -> PushdownSplicePlan:
    """Compile (Y_0, R*) into alternating frozen invariant spans and typed editable holes."""
    src = pdg.source_text
    unknown = set(editable_region) - set(pdg.units)
    if unknown:
        raise ValueError(f"Unknown editable units: {sorted(unknown)}")
    editable_intervals: List[Tuple[int, int, str]] = []
    for uid in pdg.unit_order:
        if uid in editable_region:
            u = pdg.units[uid]
            editable_intervals.append((u.start_char, u.end_char, uid))
    editable_intervals.sort(key=lambda x: x[0])

    frozen_spans: List[FrozenSpan] = []
    holes: List[EditableHole] = []
    cursor = 0
    edit_chars = 0

    for idx, (s_char, e_char, uid) in enumerate(editable_intervals):
        if not (cursor <= s_char < e_char <= len(src)):
            raise ValueError("Editable units overlap or fall outside the source")
        f_txt = src[cursor:s_char]
        frozen_spans.append(FrozenSpan(len(frozen_spans), cursor, s_char, f_txt))
        next_start = editable_intervals[idx + 1][0] if idx + 1 < len(editable_intervals) else len(src)
        following_anchor = src[e_char : min(len(src), max(e_char + 32, next_start))][:48]
        orig_txt = src[s_char:e_char]
        edit_chars += len(orig_txt)
        holes.append(
            EditableHole(
                hole_index=len(holes),
                unit_ids=(uid,),
                domain=pdg.domain,
                original_text=orig_txt,
                following_anchor_prefix=following_anchor,
            )
        )
        cursor = e_char

    frozen_spans.append(FrozenSpan(len(frozen_spans), cursor, len(src), src[cursor:]))
    return PushdownSplicePlan(
        domain=pdg.domain,
        frozen_spans=frozen_spans,
        holes=holes,
        total_original_chars=len(src),
        editable_original_chars=edit_chars,
    )


class PushdownBoundaryAutomaton:
    """Stack-tracked lexical & delimiter automaton preventing runaway hole generation into frozen spans."""

    def __init__(self, domain: str):
        self.domain = domain

    def sanitize_and_bound_hole(self, candidate_hole_text: str, hole: EditableHole) -> Tuple[str, bool]:
        """Bound complete units; delimiters inside strings/comments are not boundaries."""
        txt = candidate_hole_text
        if self.domain == "python":
            try:
                tree = ast.parse(txt)
                first = tree.body[0]
                if not isinstance(first, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    return txt, False
                # Parse first, so strings containing another function header do
                # not trigger substring-based truncation. Limit to one unit.
                bounded = "".join(txt.splitlines(keepends=True)[:first.end_lineno])
                ast.parse(bounded)
                is_balanced = True
            except (SyntaxError, IndexError):
                return txt, False
        else:
            pairs, closers = {"(": ")", "[": "]", "{": "}"}, {")": "(", "]": "[", "}": "{"}
            stack, quote, comment = [], None, None
            i, end, opened, malformed = 0, len(txt), False, False
            stop_at_root = hole.unit_ids[0] != "final_select"
            while i < len(txt):
                ch, nxt = txt[i], txt[i:i+2]
                if comment == "line":
                    if ch == "\n": comment = None
                    i += 1; continue
                if comment == "block":
                    if nxt == "*/": comment = None; i += 2
                    else: i += 1
                    continue
                if quote:
                    if ch == quote:
                        if self.domain == "sql" and i + 1 < len(txt) and txt[i + 1] == quote:
                            i += 2; continue
                        quote = None
                    elif ch == "\\" and self.domain == "iac":
                        i += 2; continue
                    i += 1; continue
                if nxt == "/*": comment = "block"; i += 2; continue
                if (self.domain == "sql" and nxt == "--") or (self.domain == "iac" and (nxt == "//" or ch == "#")):
                    comment = "line"; i += 1; continue
                if ch in ("'", '"'):
                    quote = ch; i += 1; continue
                if ch in pairs:
                    stack.append(ch); opened = True
                elif ch in closers:
                    if not stack or stack[-1] != closers[ch]:
                        malformed = True; break
                    stack.pop()
                    if stop_at_root and not stack:
                        end = i + 1; break
                i += 1
            bounded = txt[:end]
            is_balanced = not malformed and not stack and quote is None and comment != "block"
            if stop_at_root:
                is_balanced = is_balanced and opened
        # Preserve original newline parity for deterministic splicing.
        if hole.original_text.endswith("\n") and not bounded.endswith("\n"):
            bounded += "\n"
        elif not hole.original_text.endswith("\n") and bounded.endswith("\n"):
            bounded = bounded.rstrip("\n")

        return bounded, is_balanced


def assemble_spliced_artifact(
    plan: PushdownSplicePlan,
    hole_generations: Dict[int, str],
    enforce_automaton: bool = True,
) -> Tuple[str, Dict[int, bool]]:
    """ deterministically splice frozen spans F_0..F_m around bounded hole generations H_1..H_m."""
    automaton = PushdownBoundaryAutomaton(plan.domain)
    parts: List[str] = []
    hole_validity: Dict[int, bool] = {}

    for idx, hole in enumerate(plan.holes):
        parts.append(plan.frozen_spans[idx].verbatim_text)
        raw_gen = hole_generations.get(idx, hole.original_text)
        if enforce_automaton:
            bounded_gen, ok = automaton.sanitize_and_bound_hole(raw_gen, hole)
            # Invalid candidates remain visible to the evaluator; no hidden repair.
            hole_validity[idx] = ok
            parts.append(bounded_gen)
        else:
            hole_validity[idx] = True
            parts.append(raw_gen)

    parts.append(plan.frozen_spans[-1].verbatim_text)
    return "".join(parts), hole_validity


def validate_splice_plan(plan: PushdownSplicePlan) -> str:
    """Reconstruct and validate the original partition before trusting a plan."""
    if len(plan.frozen_spans) != len(plan.holes) + 1:
        raise ValueError("A splice plan must alternate frozen spans and holes")
    cursor, original, editable, seen = 0, [], 0, set()
    for index, span in enumerate(plan.frozen_spans):
        if (span.span_index != index or span.start_char != cursor
                or span.end_char != cursor + len(span.verbatim_text)):
            raise ValueError("Frozen span offsets or ordering are inconsistent")
        original.append(span.verbatim_text)
        cursor = span.end_char
        if index < len(plan.holes):
            hole = plan.holes[index]
            if (hole.hole_index != index or hole.domain != plan.domain or len(hole.unit_ids) != 1
                    or seen.intersection(hole.unit_ids) or not hole.original_text):
                raise ValueError("Editable hole identity or ordering is inconsistent")
            seen.update(hole.unit_ids)
            original.append(hole.original_text)
            cursor += len(hole.original_text)
            editable += len(hole.original_text)
    if cursor != plan.total_original_chars or editable != plan.editable_original_chars:
        raise ValueError("Splice plan lengths do not describe the reconstructed source")
    return "".join(original)


def _strict_hole_identity(text: str, hole: EditableHole) -> None:
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        raise ValueError("An editable hole must contain nonempty valid source text")
    text.encode("utf-8", errors="strict")
    if hole.domain == "python":
        tree = ast.parse(text)
        compile(tree, "<scopelock-v2-hole>", "exec")
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            raise ValueError("A Python hole must contain exactly one declaration")
        if (tree.body[0].name,) != hole.unit_ids:
            raise ValueError("Python declaration identity changed without authorization")
    elif hole.domain == "iac":
        import hcl2
        parsed = hcl2.loads(text)
        if set(parsed) != {"resource"} or len(parsed["resource"]) != 1:
            raise ValueError("An IaC hole must contain exactly one resource block")
        block = parsed["resource"][0]
        if len(block) != 1:
            raise ValueError("Malformed resource block")
        typ = next(iter(block)); resources = block[typ]
        if len(resources) != 1 or (typ + "." + next(iter(resources)),) != hole.unit_ids:
            raise ValueError("Resource identity changed without authorization")
    elif hole.domain == "sql":
        from .constrained_decoder import validate_bound_completion
        check = validate_bound_completion(hole.original_text, text, "sql", hole.unit_ids)
        if check["status"] != "PROVED":
            raise ValueError("SQL output falls outside the declared single-unit grammar")
    else:
        raise ValueError("Unsupported strict assembly domain")


def assemble_strict_spliced_artifact(plan: PushdownSplicePlan, hole_generations: Dict[int, str]) -> str:
    """Copy every frozen span exactly; reject missing, extra or malformed edits.

    This proves structural partition preservation only. Interface and behavioral
    observations require the independent verifier's separate contracts.
    """
    original = validate_splice_plan(plan)
    if set(hole_generations) != set(range(len(plan.holes))):
        raise ValueError("Exactly one generation for every authorized hole is required")
    parts = []
    for index, hole in enumerate(plan.holes):
        generation = hole_generations[index]
        if hole.original_text.endswith("\n") and not generation.endswith("\n"):
            raise ValueError("Replacement removed the original unit's terminal newline boundary")
        _strict_hole_identity(generation, hole)
        parts.extend([plan.frozen_spans[index].verbatim_text, generation])
    parts.append(plan.frozen_spans[-1].verbatim_text)
    result = "".join(parts)
    if plan.domain == "python":
        ast.parse(original)
        compile(result, "<scopelock-v2-artifact>", "exec")
    elif plan.domain == "iac":
        import hcl2
        hcl2.loads(result)
    # Parsing each hole is insufficient: concatenation can change neighboring
    # units (for example a terminal comment can swallow a following declaration).
    # Re-extract the assembled artifact and bind every protected unit to its
    # original source, in addition to the copied-string partition property.
    from .pdg import extract_pdg
    before, after = extract_pdg(original, plan.domain), extract_pdg(result, plan.domain)
    if before.unit_order != after.unit_order or set(before.units) != set(after.units):
        raise ValueError("Assembly changed structural unit identities or ordering")
    editable = {uid for hole in plan.holes for uid in hole.unit_ids}
    for uid in set(before.units) - editable:
        if before.units[uid].source_text != after.units[uid].source_text:
            raise ValueError("Assembly altered the parsed extent of a protected unit")
    return result
