"""Phase 5: Genuine Inference-Time Token-Level Constrained Decoding & Frozen-Span Splicing."""

from __future__ import annotations
import ast
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .pdg import ProgramDependenceGraph


@dataclass(frozen=True)
class FrozenSpan:
    """Immutable character/byte interval F_j enforced deterministically without sampling."""
    span_index: int
    start_char: int
    end_char: int
    verbatim_text: str


@dataclass(frozen=True)
class EditableHole:
    """Typed grammar hole H_j with dependency-conditioned signature & identifier constraints."""
    hole_index: int
    unit_ids: Tuple[str, ...]
    domain: str
    original_text: str
    following_anchor_prefix: str
    required_header_prefix: Optional[str] = None      # Enforced when PRESERVE_INTERFACE is active
    required_param_names: Tuple[str, ...] = ()        # Enforced when COMPATIBLE_ADAPTER is active
    forbidden_global_mutations: Tuple[str, ...] = ()  # Protected global state names forbidden from `global X`


@dataclass
class PushdownSplicePlan:
    """Validated non-overlapping partition F_0, H_1, F_1, ..., H_m, F_m of Y_0."""
    domain: str
    frozen_spans: List[FrozenSpan]
    holes: List[EditableHole]
    total_original_chars: int
    editable_original_chars: int

    @property
    def editable_fraction(self) -> float:
        return self.editable_original_chars / max(1, self.total_original_chars)


def compile_splice_plan(
    pdg: ProgramDependenceGraph,
    editable_region: Set[str],
    interface_locked_units: Optional[Set[str]] = None,
    adapter_units: Optional[Set[str]] = None,
) -> PushdownSplicePlan:
    """Compile (Y_0, R*) into validated non-overlapping frozen spans and dependency-conditioned holes."""
    interface_locked_units = interface_locked_units or set()
    adapter_units = adapter_units or set()
    src = pdg.source_text

    editable_intervals: List[Tuple[int, int, str]] = []
    for uid in pdg.unit_order:
        if uid in editable_region:
            u = pdg.units[uid]
            editable_intervals.append((u.start_char, u.end_char, uid))
    editable_intervals.sort(key=lambda x: x[0])

    # Phase 5.3: Strictly validate non-overlapping source intervals [s_j, e_j)
    prev_end = 0
    for s_char, e_char, uid in editable_intervals:
        if s_char < prev_end or e_char < s_char or e_char > len(src):
            raise ValueError(f"Overlapping or out-of-bounds editable interval [{s_char}, {e_char}) for {uid}")
        prev_end = e_char

    protected_globals: Tuple[str, ...] = tuple(
        sorted(
            sym
            for uid in pdg.unit_order
            if uid not in editable_region and pdg.units[uid].unit_kind == "module_state"
            for sym in pdg.units[uid].exported_symbols
        )
    )

    frozen_spans: List[FrozenSpan] = []
    holes: List[EditableHole] = []
    cursor = 0
    edit_chars = 0

    for idx, (s_char, e_char, uid) in enumerate(editable_intervals):
        frozen_spans.append(FrozenSpan(len(frozen_spans), cursor, s_char, src[cursor:s_char]))
        next_start = editable_intervals[idx + 1][0] if idx + 1 < len(editable_intervals) else len(src)
        following_anchor = src[e_char : min(len(src), max(e_char + 40, next_start))][:56]
        orig_txt = src[s_char:e_char]
        edit_chars += len(orig_txt)

        u = pdg.units[uid]
        req_header: Optional[str] = None
        req_params: Tuple[str, ...] = ()
        if uid in interface_locked_units:
            # Lock exact declaration header line (e.g. `def foo(a, b):`)
            first_line = orig_txt.splitlines()[0].strip()
            if first_line:
                req_header = first_line
        elif uid in adapter_units and u.domain == "python" and u.unit_kind == "function":
            # Adapter must preserve exact leading signature prefix up to closing `)` before optional trailing defaults
            first_line = orig_txt.splitlines()[0].strip()
            close_p = first_line.rfind(")")
            if close_p != -1 and first_line.startswith(("def ", "async def ")):
                req_header = first_line[:close_p].rstrip()
            elif u.param_names:
                req_header = f"def {uid}({', '.join(u.param_names)}"
            else:
                req_header = f"def {uid}("
            req_params = u.param_names

        holes.append(
            EditableHole(
                hole_index=len(holes),
                unit_ids=(uid,),
                domain=pdg.domain,
                original_text=orig_txt,
                following_anchor_prefix=following_anchor,
                required_header_prefix=req_header,
                required_param_names=req_params,
                forbidden_global_mutations=protected_globals,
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


@dataclass(frozen=True)
class IncrementalParserState:
    """Immutable lexer, pushdown-delimiter, and Python-indentation parser state for token masking."""
    domain: str
    stack: Tuple[str, ...] = ()
    in_single: bool = False
    in_double: bool = False
    in_triple_single: bool = False
    in_triple_double: bool = False
    in_line_comment: bool = False
    escaped: bool = False
    at_line_start: bool = True
    current_indent: int = 0
    expect_indent_gt: Optional[int] = None
    seen_header_newline: bool = False
    seen_body_token: bool = False
    seen_root_opener: bool = False
    closed_root_block: bool = False
    tail_window: str = ""  # Last 64 chars for multi-token keyword/anchor boundary checks

    def is_accepting_for_eos(self) -> bool:
        """EOS is admissible ONLY in a balanced, unquoted, non-empty accepting parser state."""
        if self.stack or self.in_single or self.in_double or self.in_triple_single or self.in_triple_double or self.escaped:
            return False
        if self.domain == "python":
            return self.seen_header_newline and self.seen_body_token and self.expect_indent_gt is None
        if self.domain in ("sql", "iac"):
            return self.seen_body_token
        return True


def advance_parser_state(
    state: IncrementalParserState,
    piece: str,
) -> Optional[IncrementalParserState]:
    """Advance incremental parser state across an arbitrary multi-character subword token piece.

    Returns `None` if `piece` performs an inadmissible grammatical transition (unmatched closer,
    invalid Python indentation after ':' block header, or stray characters after root block close).
    """
    if not piece:
        return state

    stack = list(state.stack)
    in_s = state.in_single
    in_d = state.in_double
    in_ts = state.in_triple_single
    in_td = state.in_triple_double
    in_c = state.in_line_comment
    esc = state.escaped
    at_ls = state.at_line_start
    cur_ind = state.current_indent
    exp_gt = state.expect_indent_gt
    seen_hdr_nl = state.seen_header_newline
    seen_body = state.seen_body_token
    seen_open = state.seen_root_opener
    closed_root = state.closed_root_block
    tail = state.tail_window
    dom = state.domain

    pairs = {"(": ")", "[": "]", "{": "}"}
    closers = {")": "(", "]": "[", "}": "{"}

    i = 0
    n = len(piece)
    while i < n:
        ch = piece[i]
        nxt2 = (tail + piece[: i + 1])[-3:]

        if closed_root and ch not in " \t\r\n":
            return None  # Reject spillover tokens after balanced SQL CTE / IaC block close!

        if in_c:
            if ch == "\n":
                in_c = False
                at_ls = True
                cur_ind = 0
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if esc:
            esc = False
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if in_ts:
            if nxt2 == "'''":
                in_ts = False
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if in_td:
            if nxt2 == '"""':
                in_td = False
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if in_s:
            if ch == "\\":
                esc = True
            elif ch == "\n" and dom == "python":
                return None  # Unescaped newline inside single-line Python string literal
            elif ch == "'":
                in_s = False
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if in_d:
            if ch == "\\":
                esc = True
            elif ch == "\n" and dom == "python":
                return None
            elif ch == '"':
                in_d = False
            tail = (tail + ch)[-64:]
            i += 1
            continue

        # Normal code state
        if ch == "\n":
            # Check if line ended with ':' outside nested parens in Python -> next non-empty line must indent!
            stripped_tail = tail.rstrip(" \t\r")
            if dom == "python" and not stack and stripped_tail.endswith(":"):
                exp_gt = cur_ind
                seen_hdr_nl = True
            elif seen_hdr_nl or dom != "python":
                pass
            at_ls = True
            cur_ind = 0
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if at_ls:
            if ch == " ":
                cur_ind += 1
                tail = (tail + ch)[-64:]
                i += 1
                continue
            if ch == "\t":
                cur_ind += 4
                tail = (tail + ch)[-64:]
                i += 1
                continue
            if ch == "\r":
                i += 1
                continue
            # First non-whitespace character on this line
            at_ls = False
            if dom == "python" and not stack:
                is_comment = (ch == "#")
                if not is_comment:
                    if exp_gt is not None:
                        if cur_ind <= exp_gt:
                            return None  # Python IndentationError: expected indented block after ':'
                        exp_gt = None
                        seen_body = True
                    elif seen_hdr_nl and cur_ind > 0:
                        seen_body = True

        # Comment start check
        if (dom in ("python", "iac") and ch == "#") or (dom == "sql" and ch == "-" and tail.endswith("-")):
            in_c = True
            tail = (tail + ch)[-64:]
            i += 1
            continue

        # String literal start check
        if ch == "'" and dom != "iac":
            if dom == "python" and (tail + ch).endswith("'''"):
                in_s = False
                in_ts = True
            else:
                in_s = True
            if dom != "python":
                seen_body = True
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if ch == '"':
            if dom == "python" and (tail + ch).endswith('"""'):
                in_d = False
                in_td = True
            else:
                in_d = True
            if dom != "python":
                seen_body = True
            tail = (tail + ch)[-64:]
            i += 1
            continue

        if ch in pairs:
            stack.append(ch)
            if (dom == "sql" and ch == "(") or (dom == "iac" and ch == "{"):
                seen_open = True
            if dom != "python":
                seen_body = True
        elif ch in closers:
            if not stack or stack[-1] != closers[ch]:
                return None  # Inadmissible unmatched closing delimiter!
            stack.pop()
            if not stack and seen_open and dom in ("sql", "iac"):
                closed_root = True
                seen_body = True
        elif not ch.isspace():
            if dom != "python" or seen_hdr_nl:
                seen_body = True

        tail = (tail + ch)[-64:]
        i += 1

    return IncrementalParserState(
        domain=dom,
        stack=tuple(stack),
        in_single=in_s,
        in_double=in_d,
        in_triple_single=in_ts,
        in_triple_double=in_td,
        in_line_comment=in_c,
        escaped=esc,
        at_line_start=at_ls,
        current_indent=cur_ind,
        expect_indent_gt=exp_gt,
        seen_header_newline=seen_hdr_nl,
        seen_body_token=seen_body,
        seen_root_opener=seen_open,
        closed_root_block=closed_root,
        tail_window=tail,
    )


class VocabularyPieceIndex:
    """Cached tokenizer vocabulary decoder + state-mask memoizer for fast GPU LogitsProcessor execution."""

    _GLOBAL_CACHE: Dict[int, "VocabularyPieceIndex"] = {}

    def __init__(self, tokenizer: object):
        self.tokenizer = tokenizer
        vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))  # type: ignore[arg-type]
        # Account for added special tokens
        try:
            total_len = max(vocab_size, len(tokenizer))  # type: ignore[arg-type]
        except Exception:
            total_len = vocab_size
        self.vocab_size = total_len
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)

        self.pieces: List[str] = [""] * total_len
        self.interesting_token_ids: List[int] = []
        self.pure_ident_token_ids: List[int] = []
        self.markdown_fence_ids: List[int] = []

        special_chars = set("()[]{}'\"\\#-\n\r\t:`")
        for tid in range(total_len):
            try:
                piece = tokenizer.decode([tid], clean_up_tokenization_spaces=False)  # type: ignore[attr-defined]
            except Exception:
                piece = ""
            self.pieces[tid] = piece
            if "```" in piece:
                self.markdown_fence_ids.append(tid)
            elif any(c in special_chars or c == " " for c in piece):
                self.interesting_token_ids.append(tid)
            else:
                self.pure_ident_token_ids.append(tid)

        # Parser-state -> invalid token ID list cache
        self.state_invalid_cache: Dict[Tuple[object, ...], List[int]] = {}

    @classmethod
    def get_or_build(cls, tokenizer: object) -> "VocabularyPieceIndex":
        key = id(tokenizer)
        if key not in cls._GLOBAL_CACHE:
            cls._GLOBAL_CACHE[key] = cls(tokenizer)
        return cls._GLOBAL_CACHE[key]


try:
    from transformers import LogitsProcessor as _HFLogitsProcessor  # type: ignore
except Exception:
    _HFLogitsProcessor = object  # type: ignore


class ScopeLockTokenConstraintProcessor(_HFLogitsProcessor):
    """Genuine Hugging Face `LogitsProcessor` enforcing grammar + dependency constraints at every token step.

    Enforces during generation:
    1. Balanced pushdown delimiter transitions `( [ {` and string-escape lexical validity across subword pieces.
    2. Python block indentation requirements after `:` headers and incomplete UTF-8 byte tolerance.
    3. Dependency-conditioned header/parameter prefix constraints (`PRESERVE_INTERFACE` / `COMPATIBLE_ADAPTER`).
    4. Protection against markdown code-fence pollution, frozen-anchor spillover, and unauthorized `global` writes.
    5. Accepting-state `EOS` gating (prevents premature hole termination while delimiters or quotes remain open).
    """

    def __init__(
        self,
        tokenizer: object,
        hole: EditableHole,
        prompt_input_len: int,
        enable_grammar_mask: bool = True,
        enable_dependency_mask: bool = True,
    ):
        self.tokenizer = tokenizer
        self.hole = hole
        self.prompt_input_len = prompt_input_len
        self.enable_grammar_mask = enable_grammar_mask
        self.enable_dependency_mask = enable_dependency_mask
        self.vindex = VocabularyPieceIndex.get_or_build(tokenizer)
        self.mask_applications = 0
        self.masked_token_total = 0

        anchor = hole.following_anchor_prefix.lstrip("\r\n ")
        self.anchor_head = anchor.splitlines()[0].strip() if len(anchor) >= 8 else ""
        if hole.unit_ids and hole.unit_ids[0] == "final_select":
            self.is_sql_final_select = True
        else:
            self.is_sql_final_select = False

    def compute_invalid_token_ids(self, generated_ids: List[int]) -> List[int]:
        """Compute list of inadmissible vocabulary token IDs at the current autoregressive step."""
        raw_bytes_ok = True
        try:
            gen_text = self.tokenizer.decode(generated_ids, clean_up_tokenization_spaces=False)  # type: ignore[attr-defined]
        except Exception:
            gen_text = ""
            raw_bytes_ok = False

        # Incomplete multi-byte UTF-8 sequence (replacement char \ufffd at tail): allow byte continuation tokens
        if "\ufffd" in gen_text[-4:] or not raw_bytes_ok:
            return list(self.vindex.markdown_fence_ids)

        invalid: Set[int] = set(self.vindex.markdown_fence_ids)

        # Reconstruct current parser state from generated prefix
        state = IncrementalParserState(domain=self.hole.domain)
        for ch_idx in range(0, len(gen_text), 32):
            nxt = advance_parser_state(state, gen_text[ch_idx : ch_idx + 32])
            if nxt is None:
                break
            state = nxt

        # If SQL CTE or IaC resource root block just closed cleanly, force EOS / newline only!
        if self.enable_grammar_mask and state.closed_root_block and not self.is_sql_final_select:
            eos_id = self.vindex.eos_token_id
            allowed = {eos_id} if eos_id is not None else set()
            for tid, piece in enumerate(self.vindex.pieces):
                if piece in ("\n", "\r\n"):
                    allowed.add(tid)
            return [tid for tid in range(self.vindex.vocab_size) if tid not in allowed]

        # 1. Whitespace-tolerant dependency-conditioned header prefix constraint (Phase 5.2, GAD-safe)
        req_hdr = self.hole.required_header_prefix
        if self.enable_dependency_mask and req_hdr:
            def _norm_ws(s: str) -> str:
                # Collapse runs of whitespace and remove optional spaces right after '(' or ','
                s1 = re.sub(r"\s+", " ", s.lstrip())
                s1 = re.sub(r"\(\s+", "(", s1)
                s1 = re.sub(r",\s+", ",", s1)
                return s1

            norm_req = _norm_ws(req_hdr)
            norm_gen = _norm_ws(gen_text)
            if len(norm_gen) < len(norm_req):
                admissible_hdr: List[int] = []
                for tid, piece in enumerate(self.vindex.pieces):
                    if not piece or tid in invalid:
                        continue
                    norm_cand = _norm_ws(gen_text + piece)
                    if norm_req.startswith(norm_cand) or norm_cand.startswith(norm_req):
                        admissible_hdr.append(tid)
                if admissible_hdr:
                    allow_set = set(admissible_hdr)
                    return [tid for tid in range(self.vindex.vocab_size) if tid not in allow_set]

        # 2. Grammar & Indentation Pushdown State Masking with State-Key Caching (Phase 5.1 & 5.4)
        if self.enable_grammar_mask:
            cache_key = (
                state.domain,
                state.stack,
                state.in_single,
                state.in_double,
                state.in_triple_single,
                state.in_triple_double,
                state.in_line_comment,
                state.escaped,
                state.at_line_start,
                state.current_indent,
                state.expect_indent_gt,
                state.seen_header_newline,
                state.seen_body_token,
                state.closed_root_block,
                state.tail_window[-3:],
            )
            cached_bad = self.vindex.state_invalid_cache.get(cache_key)
            if cached_bad is None:
                bad_list: List[int] = []
                # If at_line_start with mandatory Python indent > expect_indent_gt, pure identifiers without leading space fail!
                if (
                    state.domain == "python"
                    and state.at_line_start
                    and not state.stack
                    and state.expect_indent_gt is not None
                    and state.current_indent <= state.expect_indent_gt
                ):
                    bad_list.extend(self.vindex.pure_ident_token_ids)

                for tid in self.vindex.interesting_token_ids:
                    piece = self.vindex.pieces[tid]
                    if not piece:
                        continue
                    if advance_parser_state(state, piece) is None:
                        bad_list.append(tid)
                self.vindex.state_invalid_cache[cache_key] = bad_list
                cached_bad = bad_list

            invalid.update(cached_bad)

            # Gate EOS token unless parser is in a valid accepting state!
            eos_id = self.vindex.eos_token_id
            if eos_id is not None and not state.is_accepting_for_eos():
                invalid.add(eos_id)

        # 3. Dependency-conditioned forbidden global state mutation & anchor spillover check
        if self.enable_dependency_mask:
            tail_low = gen_text[-40:]
            if "global " in tail_low and self.hole.forbidden_global_mutations:
                for g_sym in self.hole.forbidden_global_mutations:
                    for tid, piece in enumerate(self.vindex.pieces):
                        if piece and g_sym.startswith(piece.strip()) and (tail_low + piece).endswith(f"global {piece.strip()}"):
                            invalid.add(tid)

            # If model starts emitting the next frozen span's header after line 1, force EOS immediately
            if self.anchor_head and "\n" in gen_text:
                first_nl = gen_text.find("\n")
                if self.anchor_head[:12] in gen_text[first_nl + 1 :]:
                    eos_id = self.vindex.eos_token_id
                    if eos_id is not None:
                        return [tid for tid in range(self.vindex.vocab_size) if tid != eos_id]

        return list(invalid)

    def __call__(self, input_ids: object, scores: object) -> object:
        """Hugging Face `LogitsProcessor.__call__(input_ids, scores) -> scores` interface."""
        self.mask_applications += 1
        # Supports batch_size >= 1 PyTorch tensors or NumPy arrays
        batch_size = input_ids.shape[0]  # type: ignore[attr-defined]
        for b in range(batch_size):
            seq = input_ids[b][self.prompt_input_len :].tolist()  # type: ignore[index]
            bad_ids = self.compute_invalid_token_ids(seq)
            if bad_ids:
                # Keep indices strictly within scores.shape[1] and never mask ALL tokens
                vocab_width = int(scores.shape[1])  # type: ignore[attr-defined]
                valid_bad = [i for i in bad_ids if 0 <= i < vocab_width]
                if valid_bad and len(valid_bad) < vocab_width:
                    if type(scores).__module__.startswith("torch"):
                        import torch
                        idx_tensor = torch.tensor(valid_bad, dtype=torch.long, device=scores.device)  # type: ignore[attr-defined]
                        scores[b, idx_tensor] = -float("inf")  # type: ignore[index]
                    else:
                        scores[b, valid_bad] = -float("inf")  # type: ignore[index]
                    self.masked_token_total += len(valid_bad)
        return scores


class PushdownBoundaryAutomaton:
    """Boundary-safe assembly check complementing token-level constrained decoding."""

    def __init__(self, domain: str):
        self.domain = domain

    def sanitize_and_bound_hole(self, candidate_hole_text: str, hole: EditableHole) -> Tuple[str, bool]:
        txt = candidate_hole_text
        # Strip accidental markdown fences if token masking was disabled in an ablation
        if "```" in txt:
            txt = "\n".join(ln for ln in txt.splitlines() if not ln.strip().startswith("```"))

        anchor = hole.following_anchor_prefix.lstrip("\r\n ")
        if len(anchor) >= 8:
            anchor_head = anchor.splitlines()[0].strip()
            if len(anchor_head) >= 8:
                first_nl = txt.find("\n")
                if first_nl != -1:
                    spill_pos = txt.find(anchor_head, first_nl + 1)
                    if spill_pos != -1:
                        txt = txt[:spill_pos]

        stack: List[str] = []
        in_s = False
        in_d = False
        esc = False
        valid_end = len(txt)
        pairs = {"(": ")", "[": "]", "{": "}"}
        closers = {")": "(", "]": "[", "}": "{"}

        for idx, ch in enumerate(txt):
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if not in_d and ch == "'" and self.domain != "iac":
                in_s = not in_s
                continue
            if not in_s and ch == '"':
                in_d = not in_d
                continue
            if in_s or in_d:
                continue
            if ch in pairs:
                stack.append(ch)
            elif ch in closers:
                if not stack or stack[-1] != closers[ch]:
                    valid_end = idx
                    break
                stack.pop()
                if self.domain in ("sql", "iac") and not stack and hole.unit_ids[0] != "final_select":
                    valid_end = idx + 1
                    break

        bounded = txt[:valid_end]
        is_balanced = (not stack) and (not in_s) and (not in_d)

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
    """Deterministically copy immutable frozen spans F_0..F_m around generated holes H_1..H_m."""
    automaton = PushdownBoundaryAutomaton(plan.domain)
    parts: List[str] = []
    hole_validity: Dict[int, bool] = {}

    for idx, hole in enumerate(plan.holes):
        parts.append(plan.frozen_spans[idx].verbatim_text)
        raw_gen = hole_generations.get(idx, hole.original_text)
        if enforce_automaton:
            bounded_gen, ok = automaton.sanitize_and_bound_hole(raw_gen, hole)
            hole_validity[idx] = ok
            parts.append(bounded_gen)
        else:
            hole_validity[idx] = True
            parts.append(raw_gen)

    parts.append(plan.frozen_spans[-1].verbatim_text)
    return "".join(parts), hole_validity
