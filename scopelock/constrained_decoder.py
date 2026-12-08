"""Token-byte grammar masks for explicit, deliberately restricted editing fragments.

XGrammar is the existing parsing/masking engine; ScopeLock supplies region-derived
grammars and obligation metadata. Neither finite tests nor grammar membership
establish general semantic preservation. Unsupported inputs fail closed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import platform
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from importlib.metadata import version
from typing import Any


class UnsupportedGrammar(ValueError):
    """The requested original unit or obligation is outside the implemented fragment."""


class ConstrainedGenerationError(RuntimeError):
    pass


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def _literal(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _alternatives(values) -> str:
    values = sorted(set(values))
    if not values:
        raise UnsupportedGrammar("A required finite symbol set is empty")
    return " | ".join(_literal(s) for s in values)


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value.isidentifier() or keyword.iskeyword(value):
        raise UnsupportedGrammar("Invalid identifier in a decoding obligation")
    return value


@dataclass(frozen=True)
class GrammarSpec:
    domain: str
    ebnf: str
    constraints: dict = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    post_generation_obligations: tuple[str, ...] = ()
    original_text: str = ""
    unit_ids: tuple[str, ...] = ()

    def to_dict(self):
        parsers = {"xgrammar": version("xgrammar")}
        if self.domain == "python":
            parsers["python_ast_and_compile"] = platform.python_version()
        if self.domain == "iac":
            parsers["python-hcl2"] = version("python-hcl2")
        return {"domain": self.domain, "ebnf": self.ebnf,
                "grammar_sha256": hashlib.sha256(self.ebnf.encode()).hexdigest(),
                "constraints": self.constraints, "constraints_sha256": _digest(self.constraints),
                "assumptions": list(self.assumptions),
                "post_generation_obligations": list(self.post_generation_obligations),
                "parser_versions": parsers,
                "unit_ids": list(self.unit_ids), "historical_mask_application": "telemetry_only"}


_PY_EXPR_NODES = (ast.Name, ast.Load, ast.Store, ast.Constant, ast.BinOp, ast.UnaryOp,
                 ast.BoolOp, ast.Compare, ast.IfExp, ast.Call, ast.List, ast.Tuple,
                 ast.Dict, ast.Subscript, ast.Slice, ast.Add, ast.Sub, ast.Mult,
                 ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub,
                 ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE,
                 ast.Gt, ast.GtE, ast.Is, ast.IsNot, ast.In, ast.NotIn)


def _python_tree(source: str, max_depth: int = 4):
    try:
        tree = ast.parse(source)
        compile(tree, "<scopelock-hole>", "exec")
    except (SyntaxError, ValueError) as exc:
        raise UnsupportedGrammar("Original Python unit does not parse") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise UnsupportedGrammar("Python decoding supports one ordinary function, not classes or async")
    fn = tree.body[0]
    if fn.decorator_list or fn.type_comment or getattr(fn, "type_params", []):
        raise UnsupportedGrammar("Decorators, type comments and type parameters are unsupported")
    args = fn.args
    if args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg:
        raise UnsupportedGrammar("Only positional parameters are supported by this grammar")
    for arg in args.args:
        _identifier(arg.arg)
        if arg.annotation and not isinstance(arg.annotation, ast.Name):
            raise UnsupportedGrammar("Only simple annotation names are supported")
    if fn.returns and not isinstance(fn.returns, ast.Name):
        raise UnsupportedGrammar("Only simple return annotations are supported")
    if any(not isinstance(x, ast.Constant) or not isinstance(x.value, (int, float, bool, str, type(None)))
           for x in args.defaults):
        raise UnsupportedGrammar("Only literal default arguments are supported")
    def block(statements, depth):
        if depth > max_depth:
            raise UnsupportedGrammar("Python indentation depth exceeds the declared bound")
        for stmt in statements:
            if isinstance(stmt, ast.If):
                block(stmt.body, depth + 1)
                block(stmt.orelse, depth + 1)
                expressions = [stmt.test]
            elif isinstance(stmt, ast.Return):
                expressions = [stmt.value] if stmt.value is not None else []
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                expressions = [stmt.value]
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                expressions = [stmt.value, stmt.op]
            elif isinstance(stmt, ast.Pass):
                expressions = []
            else:
                raise UnsupportedGrammar(f"Unsupported Python statement: {type(stmt).__name__}")
            for expression in expressions:
                for sub in ast.walk(expression):
                    if not isinstance(sub, _PY_EXPR_NODES):
                        raise UnsupportedGrammar(f"Unsupported Python expression: {type(sub).__name__}")
                    if isinstance(sub, ast.Call) and (not isinstance(sub.func, ast.Name) or sub.keywords):
                        raise UnsupportedGrammar("Only direct, positional function calls are supported")
                    if isinstance(sub, ast.Constant) and not isinstance(sub.value, (int, float, bool, str, type(None))):
                        raise UnsupportedGrammar("Unsupported Python literal")
                    if isinstance(sub, ast.Dict) and any(k is None for k in sub.keys):
                        raise UnsupportedGrammar("Dictionary unpacking is unsupported")
    block(fn.body, 1)
    return fn


_PY_EXPRESSIONS = r'''
expr ::= bool-expr (" if " bool-expr " else " expr)?
bool-expr ::= comparison ((" and " | " or ") comparison)*
comparison ::= sum ((" == " | " != " | " <= " | " >= " | " < " | " > " | " is " | " is not " | " in " | " not in ") sum)*
sum ::= product ((" + " | " - ") product)*
product ::= unary ((" * " | " / " | " // " | " % " | " ** ") unary)*
unary ::= ("+" | "-" | "not ")? atom
atom ::= primary ("[" expr "]")*
primary ::= number | string | "True" | "False" | "None" | identifier | call | "(" expr ")" | "[" (expr (", " expr)* ","?)? "]" | "{" (expr ": " expr (", " expr ": " expr)* ","?)? "}" | "(" expr "," (" " expr (", " expr)* ","?)? ")"
number ::= ("0" | [1-9] [0-9]*) ("." [0-9]+)?
string ::= "\"" ([^"\\\n\r\x00-\x1f] | "\\" ["\\nrt])* "\"" | "'" ([^'\\\n\r\x00-\x1f] | "\\" ['\\nrt])* "'"
'''


def _python_grammar(original, unit_ids, constraints, grammar_only):
    fn = _python_tree(original)
    if unit_ids != (fn.name,):
        raise UnsupportedGrammar("Unit identity does not match the Python function")
    names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | {a.arg for a in fn.args.args}
    names |= {fn.name, *(f"v{i}" for i in range(8))}
    names |= {_identifier(n) for n in constraints.get("additional_identifiers", [])}
    original_header = "def " + fn.name + "(" + ast.unparse(fn.args) + ")"
    if fn.returns:
        original_header += " -> " + ast.unparse(fn.returns)
    original_header += ":\n"
    header = constraints.get("python_header", original_header)
    if not header.endswith("\n"):
        header += "\n"
    declared_fn = _python_tree(header + "    pass\n")
    if declared_fn.name != fn.name:
        raise UnsupportedGrammar("A header obligation cannot rename the authorized unit")
    names |= {a.arg for a in declared_fn.args.args}
    names = {_identifier(n) for n in names}
    rules = ["identifier ::= " + _alternatives(names)]
    if grammar_only:
        # This baseline has the same fragment but no dependency/interface lock.
        # Duplicate parameters are deliberately a post-generation Python check.
        rules.append('root ::= "def " identifier "(" (identifier (", " identifier)*)? "):\\n" block1')
    else:
        rules.append("root ::= " + _literal(header) + " block1")
    calls = constraints.get("allowed_call_signatures") if not grammar_only else None
    has_call_rule = calls is None
    if calls is None:
        rules.append('call ::= identifier "(" (expr (", " expr)*)? ")"')
    else:
        alternatives = []
        for callee, arities in sorted(calls.items()):
            _identifier(callee)
            for arity in sorted(set(arities)):
                if not isinstance(arity, int) or isinstance(arity, bool) or not 0 <= arity <= 16:
                    raise UnsupportedGrammar("Call arities must be integers between 0 and 16")
                args = ' ", " '.join(["expr"] * arity)
                alternatives.append(_literal(callee + "(") + (" " + args if args else "") + ' ")"')
        if alternatives:
            rules.append("call ::= " + " | ".join(alternatives))
            has_call_rule = True
    rules.append(_PY_EXPRESSIONS if has_call_rule else _PY_EXPRESSIONS.replace(" | call", ""))
    for depth in range(1, 5):
        indent = "    " * depth
        statements = [_literal(indent + "return") + ' (" " expr)? "\\n"',
                      _literal(indent) + ' identifier " = " expr "\\n"',
                      _literal(indent) + ' identifier (" += " | " -= " | " *= " | " /= " | " //= " | " %= " | " **= ") expr "\\n"',
                      _literal(indent + "pass\n")]
        if depth < 4:
            statements.append(_literal(indent + "if ") + ' expr ":\\n" block' + str(depth + 1)
                              + " (" + _literal(indent + "else:\n") + " block" + str(depth + 1) + ")?")
        rules += [f"statement{depth} ::= " + " | ".join(statements), f"block{depth} ::= statement{depth}+"]
    return "\n".join(rules)


def _sql_grammar(original, unit_ids, constraints, grammar_only):
    if len(unit_ids) != 1:
        raise UnsupportedGrammar("One SQL unit per generation is supported")
    uid = unit_ids[0]
    ident = r'[a-zA-Z_] [a-zA-Z0-9_]*'
    rules = [r'ws ::= [ \t\r\n]*', r'sp ::= [ \t\r\n]+', 'identifier ::= ' + ident,
             r'column ::= identifier ("." identifier)?', r'number ::= "-"? [0-9]+ ("." [0-9]+)?',
             r'''string ::= "'" ([^'\x00] | "''")* "'"''',
             r'atom ::= column | number | string | "*" | "(" ws expr ws ")" | function "(" ws expr ws ")"',
             'function ::= "SUM" | "sum" | "COUNT" | "count" | "AVG" | "avg" | "MIN" | "min" | "MAX" | "max"',
             r'expr ::= atom (ws ("+" | "-" | "*" | "/") ws atom)*',
             r'condition ::= expr ws ("=" | "!=" | "<>" | ">" | "<" | ">=" | "<=") ws expr',
             r'where ::= sp [wW][hH][eE][rR][eE] sp condition (sp ([aA][nN][dD] | [oO][rR]) sp condition)*',
             r'group ::= sp [gG][rR][oO][uU][pP] sp [bB][yY] sp column (ws "," ws column)*',
             r'order ::= sp [oO][rR][dD][eE][rR] sp [bB][yY] sp column (sp ([aA][sS][cC] | [dD][eE][sS][cC]))?']
    columns = constraints.get("sql_output_columns") if not grammar_only else None
    if columns is not None:
        if not columns or len(set(columns)) != len(columns):
            raise UnsupportedGrammar("Declared SQL output columns must be nonempty and unique")
        projection = ' ws "," ws '.join('expr sp [aA][sS] sp ' + _literal(_identifier(c)) for c in columns)
    else:
        rules += [r'projected ::= expr (sp [aA][sS] sp identifier)?']
        projection = 'projected (ws "," ws projected)*'
    rules += ['projection ::= ' + projection,
              r'query ::= [sS][eE][lL][eE][cC][tT] sp projection sp [fF][rR][oO][mM] sp identifier where? group? order?']
    if uid == "final_select":
        rules.append('root ::= ws query ws ";"? ws')
    else:
        _identifier(uid)
        rules.append('root ::= ws ' + (_literal(uid) if not grammar_only else 'identifier') + ' sp [aA][sS] ws "(" ws query ws ")" ws')
    return "\n".join(rules)


def _iac_grammar(original, unit_ids, constraints, grammar_only):
    if len(unit_ids) != 1 or not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*', unit_ids[0]):
        raise UnsupportedGrammar("One named resource block is required")
    resource_type, name = unit_ids[0].split(".")
    rules = [r'ws ::= [ \t\r\n]*', r'sp ::= [ \t]+', r'identifier ::= [a-zA-Z_] [a-zA-Z0-9_]*',
             r'number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)?',
             r'''string ::= "\"" ([^"\\$%\n\r\x00-\x1f] | "\\" ["\\nrt])* "\""''',
             r'value ::= number | string | "true" | "false" | "null" | reference | "[" ws (value (ws "," ws value)* ws ","?)? ws "]" | "{" ws (attribute (ws attribute)*)? ws "}"']
    references = constraints.get("allowed_resource_references") if not grammar_only else None
    if references is None:
        rules.append('reference ::= identifier "." identifier ("." identifier)*')
    else:
        for ref in references:
            if not re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*(\.[a-zA-Z_][a-zA-Z0-9_]*)+', ref):
                raise UnsupportedGrammar("Invalid resource reference obligation")
        if references:
            rules.append('reference ::= ' + _alternatives(references))
        else:
            rules = [rule.replace(" | reference", "") for rule in rules]
    keys = constraints.get("allowed_attribute_keys") if not grammar_only else None
    rules.append('attribute-key ::= ' + (_alternatives([_identifier(k) for k in keys]) if keys is not None else 'identifier'))
    rules.append('attribute ::= attribute-key ws "=" ws value')
    header = ('"resource" sp string sp string' if grammar_only else _literal(f'resource "{resource_type}" "{name}"'))
    rules.append('root ::= ws ' + header + ' ws "{" ws (attribute (ws attribute)*)? ws "}" ws')
    return "\n".join(rules)


def grammar_for_hole(original_text: str, domain: str, unit_ids,
                     dependency_constraints: dict | None = None, grammar_only: bool = False) -> GrammarSpec:
    """Construct a grammar from the original unit and explicit authorized obligations.

    Nothing in this API accepts a reference solution or hidden evaluator fixture.
    SQL/HCL original membership is checked when a decoder compiles the grammar;
    obligation-changing original membership is checked against the grammar-only form.
    """
    constraints = json.loads(json.dumps(dependency_constraints or {}, allow_nan=False))
    if not isinstance(constraints, dict):
        raise UnsupportedGrammar("Decoding obligations must be a JSON object")
    allowed = {"python": {"python_header", "allowed_call_signatures", "additional_identifiers"},
               "sql": {"sql_output_columns"}, "iac": {"allowed_resource_references", "allowed_attribute_keys"}}
    if domain not in allowed or set(constraints) - allowed[domain]:
        raise UnsupportedGrammar("Unsupported domain or decoding obligation")
    unit_ids = tuple(unit_ids)
    builder = {"python": _python_grammar, "sql": _sql_grammar, "iac": _iac_grammar}[domain]
    grammar = builder(original_text, unit_ids, constraints, grammar_only)
    return GrammarSpec(domain, grammar, {"grammar_only": grammar_only, **constraints},
                       ("XGrammar token-byte matching is correct", "Original unit belongs to the declared restricted fragment",
                        "One greedy sequence; no beam search or speculative decoding", "No semantic equivalence follows from grammar membership"),
                       ("Full artifact parse and authorized-unit identity", "Behavioral contracts and relational preservation",
                        "Cross-unit obligations not supplied as supported decoding constraints"), original_text, unit_ids)


def _xgrammar():
    try:
        import xgrammar as xgr
    except ImportError as exc:
        raise RuntimeError("Install configs/decoder-requirements.lock; there is no unconstrained fallback") from exc
    if version("xgrammar") != "0.2.9":
        raise RuntimeError("The validated parser version is xgrammar==0.2.9")
    return xgr


def _check_completed(compiled, text):
    xgr = _xgrammar()
    matcher = xgr.GrammarMatcher(compiled, terminate_without_stop_token=True)
    return bool(matcher.accept_string(text.encode("utf-8", errors="strict")) and matcher.is_completed())


class ConstrainedDecoder:
    """Per-model compiler cache. Each generation owns a new incremental matcher."""
    def __init__(self, tokenizer=None, model_vocab_size=None, *, tokenizer_info=None, mask_cache_entries=128):
        self.xgr = _xgrammar()
        if tokenizer_info is None:
            if tokenizer is None or model_vocab_size is None or tokenizer.eos_token_id is None:
                raise ValueError("A tokenizer, actual model vocabulary size, and EOS are required")
            tokenizer_info = self.xgr.TokenizerInfo.from_huggingface(
                tokenizer, vocab_size=model_vocab_size, stop_token_ids=[tokenizer.eos_token_id])
        self.info = tokenizer_info
        self.compiler = self.xgr.GrammarCompiler(tokenizer_info, max_threads=1)
        self.mask_cache_entries = mask_cache_entries
        self.mask_cache = OrderedDict()
        self.compile_count = 0
        self.compiled = {}

    def compile(self, spec):
        key = hashlib.sha256(spec.ebnf.encode()).hexdigest()
        if key not in self.compiled:
            self.compiled[key] = self.compiler.compile_grammar(spec.ebnf)
            self.compile_count += 1
        return self.compiled[key]

    def _check_original(self, spec):
        if not spec.original_text:
            return
        if spec.domain == "python":
            _python_tree(spec.original_text)
        else:
            baseline = grammar_for_hole(spec.original_text, spec.domain, spec.unit_ids, grammar_only=True)
            if not _check_completed(self.compile(baseline), spec.original_text):
                raise UnsupportedGrammar("Original unit is outside the supported SQL/HCL grammar")

    def processor(self, spec: GrammarSpec, prompt_length: int):
        self._check_original(spec)
        return ScopeLockLogitsProcessor(self, spec, prompt_length)


class ScopeLockLogitsProcessor:
    """HF-compatible batch-one logits callable with real per-step masking.

    Prefix keys include every emitted token: cached masks cannot cross parser
    states. Multi-beam, changing prefixes, unexpected specials and post-EOS tokens
    are rejected. The final token is checked again after generate returns.
    """
    def __init__(self, decoder: ConstrainedDecoder, spec: GrammarSpec, prompt_length: int):
        if prompt_length < 0:
            raise ValueError("Negative prompt length")
        self.decoder, self.spec, self.prompt_length = decoder, spec, prompt_length
        self.compiled = decoder.compile(spec)
        self.matcher = decoder.xgr.GrammarMatcher(self.compiled)
        self.bitmask = decoder.xgr.allocate_token_bitmask(1, decoder.info.vocab_size)
        self.tokens = []
        self.invocations = self.mask_cache_hits = 0
        self.mask_seconds = 0.0

    def _consume(self, tokens):
        if tokens[:len(self.tokens)] != self.tokens:
            raise ConstrainedGenerationError("Generation prefix changed; beams/speculation are unsupported")
        for token in tokens[len(self.tokens):]:
            if not self.matcher.accept_token(int(token)):
                raise ConstrainedGenerationError("A generated token violates the grammar or appears after EOS")
            self.tokens.append(int(token))

    def __call__(self, input_ids, scores):
        import torch
        started = time.perf_counter()
        if tuple(scores.shape) != (1, self.decoder.info.vocab_size) or input_ids.shape[0] != 1:
            raise ConstrainedGenerationError("Only one sequence and the exact model vocabulary are supported")
        if input_ids.shape[1] < self.prompt_length:
            raise ConstrainedGenerationError("Input is shorter than the declared prompt")
        tokens = input_ids[0, self.prompt_length:].tolist()
        expected_new = 0 if self.invocations == 0 else 1
        if len(tokens) - len(self.tokens) > expected_new:
            raise ConstrainedGenerationError("A decoding step bypassed the token mask")
        self._consume(tokens)
        if self.matcher.is_terminated():
            raise ConstrainedGenerationError("Decoder was invoked after a stop token")
        key = (hashlib.sha256(self.spec.ebnf.encode()).hexdigest(), tuple(tokens))
        if key in self.decoder.mask_cache:
            self.bitmask.copy_(self.decoder.mask_cache[key]); self.mask_cache_hits += 1
            self.decoder.mask_cache.move_to_end(key)
        else:
            self.matcher.fill_next_token_bitmask(self.bitmask)
            if self.decoder.mask_cache_entries > 0:
                self.decoder.mask_cache[key] = self.bitmask.clone()
                while len(self.decoder.mask_cache) > self.decoder.mask_cache_entries:
                    self.decoder.mask_cache.popitem(last=False)
        result = scores.clone()
        self.decoder.xgr.apply_token_bitmask_inplace(result, self.bitmask.to(scores.device))
        if not torch.isfinite(result).any():
            raise ConstrainedGenerationError("No finite admissible next token; generation must abstain")
        self.invocations += 1
        self.mask_seconds += time.perf_counter() - started
        return result

    def validate_completion(self, generated_token_ids) -> dict:
        tokens = [int(t) for t in generated_token_ids]
        if self.invocations == 0 or len(tokens) > self.invocations:
            raise ConstrainedGenerationError("Completion lacks a mask callback for every emitted token")
        if len(tokens) - len(self.tokens) > 1:
            raise ConstrainedGenerationError("More than the final token bypassed the mask callback")
        self._consume(tokens)
        if not self.matcher.is_completed():
            raise ConstrainedGenerationError("Generation stopped in a non-accepting parser state")
        stop = set(self.decoder.info.stop_token_ids)
        data = b"".join(self.decoder.info.decoded_vocab[t] for t in tokens if t not in stop)
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ConstrainedGenerationError("Generation ends inside an incomplete UTF-8 sequence") from exc
        if not _check_completed(self.compiled, text):
            raise ConstrainedGenerationError("Reconstructed bytes do not satisfy the grammar")
        _postcheck_unit(text, self.spec)
        return {"text": text, "accepted": True, "grammar": self.spec.to_dict(),
                "mask_invocations": self.invocations, "mask_seconds": self.mask_seconds,
                "mask_cache_hits": self.mask_cache_hits, "cross_hole_kv_cache_reuse": False,
                "terminated_with_eos": self.matcher.is_terminated()}


def _postcheck_unit(text, spec):
    if spec.domain == "python":
        fn = _python_tree(text)
        if (fn.name,) != spec.unit_ids:
            raise ConstrainedGenerationError("Generated function identity is unauthorized")
    elif spec.domain == "iac":
        import hcl2
        try:
            parsed = hcl2.loads(text)
        except Exception as exc:
            raise ConstrainedGenerationError("Generated HCL fails the configured parser") from exc
        if len(parsed.get("resource", [])) != 1:
            raise ConstrainedGenerationError("Expected exactly one resource")
        block = parsed["resource"][0]
        typ = next(iter(block)); name = next(iter(block[typ]))
        if (typ + "." + name,) != spec.unit_ids:
            raise ConstrainedGenerationError("Generated resource identity is unauthorized")
    elif spec.domain == "sql" and spec.unit_ids != ("final_select",):
        header = re.match(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\b", text, re.IGNORECASE)
        if header is None or (header.group(1),) != spec.unit_ids:
            raise ConstrainedGenerationError("Generated CTE identity is unauthorized")
    # Full SQL engine acceptance and schema compatibility remain obligations
    # of the SQL verifier, including for syntactically admitted identifiers.


def validate_bound_completion(original_hole: str, replacement: str, domain: str, unit_ids,
                              constraints: dict | None = None, grammar_only: bool = False) -> dict:
    """Independently rebuild the grammar and recheck membership, not generation history."""
    xgr = _xgrammar()
    spec = grammar_for_hole(original_hole, domain, unit_ids, constraints, grammar_only)
    decoder = ConstrainedDecoder(tokenizer_info=xgr.TokenizerInfo([b"<eos>"], stop_token_ids=[0]))
    decoder._check_original(spec)
    accepted = _check_completed(decoder.compile(spec), replacement)
    if accepted:
        try:
            _postcheck_unit(replacement, spec)
        except (ValueError, SyntaxError, ConstrainedGenerationError):
            accepted = False
    return {"status": "PROVED" if accepted else "VIOLATED", "property": "declared_grammar_membership_and_unit_identity",
            "grammar": spec.to_dict(), "historical_mask_application": "UNKNOWN", "semantic_preservation": "UNKNOWN"}
