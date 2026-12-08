"""JSON token constraints and strict Python source assembly.

Inference-time guarantees cover a compact JSON source envelope and, when
explicitly declared and supported, an exact immutable single-line function
header. Python body syntax, unit identity and other interface obligations are
post-generation checks. SQL and IaC decoding return UNKNOWN explicitly.
"""

from __future__ import annotations
import ast
import re
import hashlib
import json
import time
from collections import OrderedDict
from importlib.metadata import version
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
    """Whole-unit source hole with explicit token-lock and postcheck metadata."""
    hole_index: int
    unit_ids: Tuple[str, ...]
    domain: str
    original_text: str
    following_anchor_prefix: str
    required_header_prefix: Optional[str] = None      # Narrow complete header token lock; AST interface postcheck
    required_param_names: Tuple[str, ...] = ()        # Compatible adapter checked after generation
    forbidden_global_mutations: Tuple[str, ...] = ()  # Explicit global declarations checked after generation
    whole_artifact: bool = False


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
    if pdg.domain != "python":
        raise UnsupportedDecoding("Only Python source assembly is validated")
    if not set(editable_region) <= set(pdg.units):
        raise DecodingRejected("Unknown editable unit identifier")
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


class UnsupportedDecoding(RuntimeError):
    status = "UNKNOWN"


class DecodingRejected(ValueError):
    status = "VIOLATED"


JSON_SOURCE_SCHEMA = {"type": "object", "properties": {"source": {"type": "string"}},
                      "required": ["source"], "additionalProperties": False}


def _exact_locked_header(hole):
    """Return only a complete, immutable, single-line ordinary function header."""
    if not hole.required_header_prefix or hole.required_param_names or hole.whole_artifact:
        return None
    tree = _parse_python(hole.original_text)
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    node = tree.body[0]
    first = hole.original_text.splitlines(keepends=True)[0]
    if (node.decorator_list or node.lineno != 1 or node.body[0].lineno <= 1
            or not first.rstrip("\r\n").endswith(":")
            or first.strip() != hole.required_header_prefix.strip()):
        return None
    return first


def _dump(node):
    return ast.dump(node, include_attributes=False) if isinstance(node, ast.AST) else None


def _parse_python(source):
    if not isinstance(source, str) or not source.strip() or "\x00" in source:
        raise DecodingRejected("Source must be a nonempty string without NUL")
    source.encode("utf-8", errors="strict")
    try:
        tree = ast.parse(source)
        compile(tree, "<scopelock-static-check>", "exec")
        return tree
    except (SyntaxError, ValueError) as exc:
        raise DecodingRejected("Python source failed static parsing/compilation") from exc


def _node_identity(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return "state:" + node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return "state:" + node.target.id
    raise UnsupportedDecoding("Only complete top-level functions/classes or single named assignments are supported")


def _interface(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return (type(node).__name__, node.name, _dump(node.args), _dump(node.returns),
                tuple(_dump(x) for x in node.decorator_list), tuple(_dump(x) for x in getattr(node, "type_params", [])))
    if isinstance(node, ast.ClassDef):
        return ("class_declaration_header", node.name, tuple(_dump(x) for x in node.bases),
                tuple(_dump(x) for x in node.keywords), tuple(_dump(x) for x in node.decorator_list))
    raise UnsupportedDecoding("No declared interface check exists for this unit kind")


def _compatible_adapter(before, after):
    if not isinstance(before, (ast.FunctionDef, ast.AsyncFunctionDef)) or type(before) is not type(after):
        raise UnsupportedDecoding("Adapter checking supports ordinary function signatures only")
    for args in (before.args, after.args):
        if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
            raise UnsupportedDecoding("Variadic, keyword-only and positional-only adapter interfaces are unsupported")
    old, new = before.args, after.args
    if [_dump(a) for a in new.args[:len(old.args)]] != [_dump(a) for a in old.args] or len(new.args) < len(old.args):
        raise DecodingRejected("Adapter changed original parameter names, ordering or annotations")
    old_defaults = [None]*(len(old.args)-len(old.defaults)) + [_dump(x) for x in old.defaults]
    new_defaults = [None]*(len(new.args)-len(new.defaults)) + [_dump(x) for x in new.defaults]
    if old_defaults != new_defaults[:len(old.args)] or any(x is None for x in new_defaults[len(old.args):]):
        raise DecodingRejected("Adapter changed an existing default or introduced a required argument")
    if _dump(before.returns) != _dump(after.returns) or [_dump(x) for x in before.decorator_list] != [_dump(x) for x in after.decorator_list]:
        raise DecodingRejected("Adapter changed return annotation or decorators")


def validate_python_hole(source: str, hole: EditableHole, *, check_dependencies=True):
    """Static postcheck. No semantic-preservation or Python decoding-grammar proof."""
    if hole.domain != "python":
        raise UnsupportedDecoding("Validated SQL/IaC decoding is unavailable")
    tree = _parse_python(source)
    if hole.whole_artifact:
        return {"syntax": "PASS", "scope": "whole_artifact", "semantic": "UNKNOWN"}
    original = _parse_python(hole.original_text)
    if len(original.body) != 1 or len(tree.body) != 1 or len(hole.unit_ids) != 1:
        raise DecodingRejected("Each editable hole must contain exactly one complete structural unit")
    before, after = original.body[0], tree.body[0]
    if _node_identity(before) != hole.unit_ids[0] or _node_identity(after) != hole.unit_ids[0] or type(before) is not type(after):
        raise DecodingRejected("Replacement changed its authorized declaration identity or kind")
    if check_dependencies:
        if hole.required_param_names:
            _compatible_adapter(before, after)
        elif hole.required_header_prefix:
            if _interface(before) != _interface(after):
                raise DecodingRejected("Declared original interface was not preserved")
        forbidden = set(hole.forbidden_global_mutations)
        if any(forbidden.intersection(node.names) for node in ast.walk(tree) if isinstance(node, ast.Global)):
            raise DecodingRejected("Explicit global declaration names protected module state")
    return {"syntax": "PASS", "unit_identity": "PASS", "interface_checks": "POST_GENERATION",
            "semantic": "UNKNOWN", "assumptions": ["Python parser/compiler correctness; no execution performed",
            "Global-declaration screening does not establish absence of aliasing, dynamic effects or side effects"]}


def parse_source_envelope(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise DecodingRejected("Duplicate JSON key")
            result[key] = value
        return result
    try:
        value = json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError) as exc:
        raise DecodingRejected("Expected one complete JSON source envelope") from exc
    if not isinstance(value, dict) or set(value) != {"source"} or not isinstance(value["source"], str):
        raise DecodingRejected("Expected exactly one JSON string property named source")
    value["source"].encode("utf-8", errors="strict")
    return value["source"]


class TokenConstraintContext:
    """Per-model tokenizer-byte metadata and cached compact JSON grammar."""
    def __init__(self, tokenizer, model_vocab_size, stop_token_ids=None, *, tokenizer_info=None):
        try:
            import xgrammar as xgr
        except ImportError as exc:
            raise UnsupportedDecoding("Install pinned xgrammar==0.2.9; no permissive fallback") from exc
        if version("xgrammar") != "0.2.9":
            raise UnsupportedDecoding("Unvalidated XGrammar version")
        if type(model_vocab_size) is not int or model_vocab_size <= 0:
            raise UnsupportedDecoding("Actual model output vocabulary width is required")
        eos = getattr(tokenizer, "eos_token_id", None)
        stops = list(stop_token_ids) if stop_token_ids is not None else ([] if eos is None else [eos])
        if not stops or any(type(t) is not int or not 0 <= t < model_vocab_size for t in stops):
            raise UnsupportedDecoding("Explicit in-vocabulary EOS token IDs are required")
        self.xgr, self.vocab_size, self.stop_ids = xgr, model_vocab_size, tuple(sorted(set(stops)))
        try:
            self.info = tokenizer_info if tokenizer_info is not None else xgr.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=model_vocab_size, stop_token_ids=list(self.stop_ids))
            if self.info.vocab_size != model_vocab_size or set(self.info.stop_token_ids) != set(self.stop_ids):
                raise UnsupportedDecoding("Tokenizer byte metadata differs from declared model vocabulary/EOS")
            self.compiler = xgr.GrammarCompiler(self.info, max_threads=1)
            self.compiled = self.compiler.compile_json_schema(JSON_SOURCE_SCHEMA, any_whitespace=False,
                indent=None, separators=(",", ":"), strict_mode=True, any_order=False)
        except UnsupportedDecoding:
            raise
        except Exception as exc:
            raise UnsupportedDecoding("Tokenizer bytes or JSON grammar could not be validated") from exc
        self.mask_cache = OrderedDict()
        self.header_grammars = {}

    def grammar_for_header(self, header):
        if header is None:
            return self.compiled
        if header not in self.header_grammars:
            prefix = '{"source":"' + json.dumps(header, ensure_ascii=False)[1:-1]
            grammar = ('root ::= ' + json.dumps(prefix, ensure_ascii=False) + ' body "\\\"}"\n'
                       r'body ::= ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))*')
            self.header_grammars[header] = self.compiler.compile_grammar(grammar)
        return self.header_grammars[header]

    def validate_envelope_bytes(self, data, hole, *, check_dependencies=True):
        """Identical final language and Python checks for masked/unmasked arms."""
        if not isinstance(data, bytes):
            raise DecodingRejected("Envelope evidence must contain exact bytes")
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise DecodingRejected("Incomplete or invalid UTF-8 output") from exc
        header = _exact_locked_header(hole) if check_dependencies else None
        compiled = self.grammar_for_header(header)
        independent = self.xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
        if not independent.accept_string(data) or not independent.is_completed():
            raise DecodingRejected("Independent declared envelope grammar replay failed")
        source = parse_source_envelope(text)
        checks = validate_python_hole(source, hole, check_dependencies=check_dependencies)
        return {"source": source, "json_envelope": text, "postchecks": checks}


class ScopeLockTokenConstraintProcessor:
    """Actual per-step JSON masking, with language/interface postchecks afterward.

    This class DOES NOT implement an incremental Python/SQL/IaC grammar. It
    constrains a compact JSON envelope and optionally an exact single-line
    immutable function header. Other dependency checks are post-generation.
    """
    def __init__(self, tokenizer, hole, prompt_input_len, enable_grammar_mask=True,
                 enable_dependency_mask=True, *, model_vocab_size=None, stop_token_ids=None,
                 context=None, deadline=None):
        if hole.domain != "python":
            raise UnsupportedDecoding("Only Python code in a JSON envelope is supported")
        if not enable_grammar_mask:
            raise UnsupportedDecoding("Use the explicit unmasked JSON-envelope branch for mask ablations")
        self.context = context or TokenConstraintContext(tokenizer, model_vocab_size, stop_token_ids)
        if model_vocab_size is not None and model_vocab_size != self.context.vocab_size:
            raise UnsupportedDecoding("Context does not match actual model vocabulary")
        self.hole, self.prompt_input_len, self.tokenizer = hole, prompt_input_len, tokenizer
        self.enable_dependency_mask = enable_dependency_mask
        self.deadline = deadline
        self.locked_header = _exact_locked_header(hole) if enable_dependency_mask else None
        self.compiled = self.context.grammar_for_header(self.locked_header)
        self.grammar_key = hashlib.sha256((self.locked_header or "<json-only>").encode()).hexdigest()
        self.matcher = self.context.xgr.GrammarMatcher(self.compiled)
        self.bitmask = self.context.xgr.allocate_token_bitmask(1, self.context.vocab_size)
        self.tokens, self.steps = [], []
        self.mask_applications = self.masked_token_total = self.mask_cache_hits = 0
        self.mask_seconds = 0.0

    def _consume(self, ids):
        if ids[:len(self.tokens)] != self.tokens:
            raise DecodingRejected("Generated token prefix changed")
        for token in ids[len(self.tokens):]:
            if not 0 <= token < self.context.vocab_size or not self.matcher.accept_token(token):
                raise DecodingRejected("Token violates the grammar or follows termination")
            self.tokens.append(token)

    def __call__(self, input_ids, scores):
        import torch
        started = time.perf_counter()
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Generation deadline reached between decoding steps")
        if tuple(scores.shape) != (1, self.context.vocab_size) or input_ids.shape[0] != 1:
            raise DecodingRejected("Only one sequence with the exact model vocabulary is supported")
        if input_ids.shape[1] < self.prompt_input_len:
            raise DecodingRejected("Prompt length exceeds current token prefix")
        ids = [int(x) for x in input_ids[0, self.prompt_input_len:].tolist()]
        expected = 0 if self.mask_applications == 0 else 1
        if len(ids)-len(self.tokens) != expected:
            raise DecodingRejected("A generation step bypassed or repeated its mask callback")
        self._consume(ids)
        if self.matcher.is_terminated():
            raise DecodingRejected("Generation continued after EOS")
        key = (self.grammar_key, tuple(ids))
        if key in self.context.mask_cache:
            self.bitmask.copy_(self.context.mask_cache[key]); self.mask_cache_hits += 1
            self.context.mask_cache.move_to_end(key)
        else:
            self.matcher.fill_next_token_bitmask(self.bitmask)
            self.context.mask_cache[key] = self.bitmask.clone()
            while len(self.context.mask_cache) > 128:
                self.context.mask_cache.popitem(last=False)
        result = scores.clone()
        self.context.xgr.apply_token_bitmask_inplace(result, self.bitmask.to(scores.device))
        if not torch.isfinite(result).any():
            raise DecodingRejected("All next-token choices are inadmissible; refusing unmasked fallback")
        elapsed = time.perf_counter()-started
        self.mask_seconds += elapsed
        self.steps.append({"step": self.mask_applications, "prefix_tokens": len(ids),
                           "json_accepting_before_sampling": bool(self.matcher.is_completed()), "mask_seconds": elapsed})
        self.mask_applications += 1
        return result

    def finalize(self, generated_ids):
        ids = [int(x) for x in generated_ids]
        if not ids or self.mask_applications != len(ids) or len(ids)-len(self.tokens) != 1:
            raise DecodingRejected("Every emitted token requires exactly one observed mask callback")
        self._consume(ids)
        if ids[-1] not in self.context.stop_ids or not self.matcher.is_terminated() or not self.matcher.is_completed():
            raise DecodingRejected("Generation did not reach accepting explicit EOS")
        try:
            data = b"".join(self.context.info.decoded_vocab[t] for t in ids if t not in self.context.stop_ids)
            text = data.decode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise DecodingRejected("Incomplete or invalid UTF-8 output") from exc
        checked = self.context.validate_envelope_bytes(data, self.hole, check_dependencies=self.enable_dependency_mask)
        return {**checked,
                "constraints_during_generation": "JSON syntax and immutable single-line header" if self.locked_header else "JSON syntax only",
                "dependency_constraints": "exact_header_prefix_during_generation; other obligations post_generation" if self.locked_header else "post_generation_only",
                "telemetry": self.telemetry()}

    def telemetry(self):
        return {"mask_applications": self.mask_applications, "mask_seconds": self.mask_seconds,
                "mask_cache_hits": self.mask_cache_hits, "steps": self.steps,
                "model_vocab_size": self.context.vocab_size, "eos_token_ids": list(self.context.stop_ids),
                "parser": "xgrammar", "parser_version": "0.2.9", "language": "compact_json_source_envelope",
                "locked_header": self.locked_header, "grammar_key": self.grammar_key,
                "historical_mask_claim": "instrumentation_not_independent_proof", "cross_call_kv_cache_reuse": False}


def _original_from_plan(plan):
    if len(plan.frozen_spans) != len(plan.holes)+1:
        raise DecodingRejected("Malformed source partition")
    pieces, cursor, editable = [], 0, 0
    seen = set()
    for i, frozen in enumerate(plan.frozen_spans):
        if frozen.span_index != i or frozen.start_char != cursor or frozen.end_char != cursor+len(frozen.verbatim_text):
            raise DecodingRejected("Malformed frozen source interval")
        pieces.append(frozen.verbatim_text); cursor = frozen.end_char
        if i < len(plan.holes):
            h = plan.holes[i]
            if h.hole_index != i or h.domain != plan.domain or len(h.unit_ids) != 1 or seen.intersection(h.unit_ids):
                raise DecodingRejected("Malformed editable source interval")
            seen.update(h.unit_ids); pieces.append(h.original_text)
            cursor += len(h.original_text); editable += len(h.original_text)
    if cursor != plan.total_original_chars or editable != plan.editable_original_chars:
        raise DecodingRejected("Source partition length mismatch")
    return "".join(pieces)


def assemble_spliced_artifact(plan, hole_generations, enforce_automaton=True):
    """Exact assembly and static rejection; no trimming, filling missing holes or repair.

    The compatibility flag does not disable structural postchecks in ablations.
    """
    if plan.domain != "python":
        raise UnsupportedDecoding("SQL/IaC assembly is unavailable in the validated decoder subset")
    original = _original_from_plan(plan)
    if set(hole_generations) != set(range(len(plan.holes))):
        raise DecodingRejected("Exactly one output is required for every authorized hole")
    pieces = []
    for i, h in enumerate(plan.holes):
        source = hole_generations[i]
        validate_python_hole(source, h, check_dependencies=True)
        if h.original_text.endswith("\n") and not source.endswith("\n"):
            raise DecodingRejected("Replacement removed an owned terminal newline boundary")
        pieces.extend((plan.frozen_spans[i].verbatim_text, source))
    pieces.append(plan.frozen_spans[-1].verbatim_text)
    edited = "".join(pieces)
    _parse_python(edited)
    from .pdg import extract_pdg
    before, after = extract_pdg(original, "python"), extract_pdg(edited, "python")
    if before.unit_order != after.unit_order or set(before.units) != set(after.units):
        raise DecodingRejected("Assembly changed structural unit identities or ordering")
    editable = {uid for h in plan.holes for uid in h.unit_ids}
    for uid in set(before.units)-editable:
        if before.units[uid].source_text != after.units[uid].source_text:
            raise DecodingRejected("Assembly changed the parsed extent of a protected unit")
    return edited, {i: True for i in range(len(plan.holes))}
