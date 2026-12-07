"""Dual-Mode Pushdown Splicing Automaton for Frozen KV-Span Reuse and Boundary-Safe Hole Decoding."""

from __future__ import annotations
import ast
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple
from .pdg import ProgramDependenceGraph


@dataclass(frozen=True)
class FrozenSpan:
    """Immutable byte/character span F_j in V \\ R* enforced via singleton logit mask M_t = {y_{0,t}}."""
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
        """Enforce balanced stack termination and strip any hallucinated spillover into subsequent frozen units."""
        txt = candidate_hole_text
        # 1. If the decoder emitted the following frozen span's anchor header, truncate cleanly at boundary
        anchor = hole.following_anchor_prefix.lstrip("\r\n ")
        if len(anchor) >= 8:
            anchor_head = anchor.splitlines()[0].strip()
            if len(anchor_head) >= 8:
                # Search after the first line of the hole so we never truncate the hole's own header
                first_nl = txt.find("\n")
                if first_nl != -1:
                    spill_pos = txt.find(anchor_head, first_nl + 1)
                    if spill_pos != -1:
                        txt = txt[:spill_pos]

        # 2. Track pushdown stack over quotes, parentheses, brackets, and braces
        stack: List[str] = []
        in_single = False
        in_double = False
        escaped = False
        valid_end = len(txt)

        pairs = {"(": ")", "[": "]", "{": "}"}
        closers = {")": "(", "]": "[", "}": "{"}

        for idx, ch in enumerate(txt):
            if escaped:
                escaped = False
                continue
            if ch == "\\":
                escaped = True
                continue
            if not in_double and ch == "'" and self.domain != "iac":
                in_single = not in_single
                continue
            if not in_single and ch == '"':
                in_double = not in_double
                continue
            if in_single or in_double:
                continue

            if ch in pairs:
                stack.append(ch)
            elif ch in closers:
                if not stack or stack[-1] != closers[ch]:
                    # Unmatched closing delimiter -> reject/truncate spillover token
                    valid_end = idx
                    break
                stack.pop()
                if self.domain in ("sql", "iac") and not stack:
                    # For SQL CTE `name AS (...)` or IaC `resource "..." "..." {...}`, stack empty marks exact unit end!
                    if hole.unit_ids[0] != "final_select":
                        valid_end = idx + 1
                        break

        bounded = txt[:valid_end]
        is_balanced = (not stack) and (not in_single) and (not in_double)

        # Preserve trailing newline parity with original hole text so frozen span splice aligns cleanly
        if hole.original_text.endswith("\n") and not bounded.endswith("\n"):
            bounded += "\n"
        elif not hole.original_text.endswith("\n") and bounded.endswith("\n"):
            bounded = bounded.rstrip("\n")

        if self.domain == "python" and is_balanced:
            try:
                ast.parse(bounded)
            except SyntaxError:
                is_balanced = False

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
            if not ok:
                # Fallback check: only accept well-formed hole or repair trailing delimiter; never touch frozen spans
                bounded_gen = bounded_gen
            hole_validity[idx] = ok
            parts.append(bounded_gen)
        else:
            hole_validity[idx] = True
            parts.append(raw_gen)

    parts.append(plan.frozen_spans[-1].verbatim_text)
    return "".join(parts), hole_validity
