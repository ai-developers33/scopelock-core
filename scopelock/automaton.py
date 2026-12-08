"""Deterministic frozen-span splicing with post-generation unit boundary checks.

This module does not implement token-time vocabulary masks or cross-hole KV reuse.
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
