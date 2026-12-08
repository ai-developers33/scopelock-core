"""Experimental editing methods with measured generation and explicit rejection.

The localizer is a likelihood heuristic. XGrammar constrains JSON syntax and
patch keys, not Python semantics. Compiler checks and strict assembly are
separate obligations. These methods are our implementations, not reproductions
of Aider, SWE-agent, or a published preservation algorithm.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import OrderedDict
from importlib.metadata import version
from typing import Any

from .ast_units import partition_artifact, assemble_replacements
from .compiler_oracle import run_pyright_diagnostics, run_sql_diagnostics
from .llr_gate import run_parallel_prefill_llr_gate

METHODS = ("full_regeneration", "preservation_prompt", "schema_full", "likelihood_localized")
SEVEN_BENCHMARK_METHODS = list(METHODS)  # Compatibility name; four experimental methods only.
DEFAULT_CONFIG = {
    "max_total_new_tokens": 1024, "max_new_tokens": 1024,
    "max_context_tokens": 8192, "max_generations": 2,
    "generation_timeout_seconds": 180.0, "compiler_timeout_seconds": 30.0,
}


class GenerationRejected(RuntimeError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def source_schema() -> dict:
    return {"type": "object", "properties": {"source": {"type": "string"}},
            "required": ["source"], "additionalProperties": False}


def patch_schema(unit_ids) -> dict:
    units = sorted(set(unit_ids))
    if not units or any(not isinstance(uid, str) or not uid for uid in units):
        raise ValueError("A patch requires nonempty authorized unit identifiers")
    replacements = {"type": "object", "properties": {uid: {"type": "string"} for uid in units},
                    "required": units, "additionalProperties": False}
    return {"type": "object", "properties": {"replacements": replacements},
            "required": ["replacements"], "additionalProperties": False}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise GenerationRejected("Duplicate JSON object key")
        result[key] = value
    return result


def parse_schema_payload(text: str, schema: dict) -> dict:
    """Independent exact-shape check for the two schemas built above."""
    try:
        payload = json.loads(text, object_pairs_hook=_unique_object,
                             parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Non-JSON constant")))
    except (ValueError, TypeError) as exc:
        raise GenerationRejected("Generation is not one complete JSON object") from exc
    expected = set(schema["required"])
    if not isinstance(payload, dict) or set(payload) != expected:
        raise GenerationRejected("JSON output keys differ from the declared schema")
    if expected == {"source"}:
        values = [payload["source"]]
    elif expected == {"replacements"}:
        replacements = payload["replacements"]
        required = set(schema["properties"]["replacements"]["required"])
        if not isinstance(replacements, dict) or set(replacements) != required:
            raise GenerationRejected("Patch is missing an authorized unit or contains an unauthorized unit")
        values = list(replacements.values())
    else:
        raise GenerationRejected("Unsupported output schema")
    if any(not isinstance(value, str) or not value.strip() or "\x00" in value for value in values):
        raise GenerationRejected("Source values must be nonempty strings without NUL")
    for value in values:
        value.encode("utf-8", errors="strict")
    return payload


def extract_code_from_response(raw: str) -> str:
    """Accept plain source or one complete fence; do not repair malformed output."""
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        raise GenerationRejected("Empty or malformed source output")
    if not raw.lstrip().startswith("```"):
        return raw
    lines = raw.splitlines(keepends=True)
    nonempty = [i for i, line in enumerate(lines) if line.strip()]
    first, last = nonempty[0], nonempty[-1]
    if first == last or not re.fullmatch(r"```(?:python|sql)?", lines[first].strip()) or lines[last].strip() != "```":
        raise GenerationRejected("Incomplete or malformed source fence")
    body = "".join(lines[first + 1:last])
    if not body.strip() or any(line.strip().startswith("```") for line in lines[first + 1:last]):
        raise GenerationRejected("Multiple or empty fenced outputs are unsupported")
    return body


def apply_aider_search_replace_blocks(original_source: str, model_output: str):
    """Legacy import name for our strict patch-format approximation, not Aider."""
    pattern = re.compile(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n>>>>>>> REPLACE", re.DOTALL)
    matches = list(pattern.finditer(model_output))
    if not matches:
        return None
    remainder = pattern.sub("", model_output)
    if remainder.strip():
        return None
    result = original_source
    for match in matches:
        search, replacement = match.groups()
        if not search or result.count(search) != 1:
            return None
        result = result.replace(search, replacement, 1)
    return result


def splice_edited_units(partition, unit_replacements, appended_code=""):
    if appended_code:
        raise GenerationRejected("Append permissions are not supported by this pilot")
    return assemble_replacements(partition, unit_replacements, authorized_units=set(unit_replacements))


class TrackedLogitsProcessor:
    """One greedy-sequence callback; optional JSON masking on every decode step."""
    def __init__(self, *, prompt_length, vocab_size, stop_ids, deadline, xgr=None,
                 compiled=None, tokenizer_info=None, schema_digest=None, mask_cache=None):
        self.prompt_length, self.vocab_size = prompt_length, vocab_size
        self.stop_ids, self.deadline = set(stop_ids), deadline
        self.xgr, self.compiled, self.info = xgr, compiled, tokenizer_info
        self.schema_digest, self.mask_cache = schema_digest, mask_cache
        self.matcher = xgr.GrammarMatcher(compiled) if compiled is not None else None
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size) if self.matcher is not None else None
        self.tokens, self.steps = [], []
        self.invocations = self.mask_invocations = self.mask_cache_hits = 0
        self.mask_seconds = 0.0

    def _consume(self, tokens):
        if tokens[:len(self.tokens)] != self.tokens:
            raise GenerationRejected("Generation prefix changed; beams and speculative generation are unsupported")
        for token in tokens[len(self.tokens):]:
            if self.tokens and self.tokens[-1] in self.stop_ids:
                raise GenerationRejected("Token emitted after a stop token")
            if not 0 <= token < self.vocab_size:
                raise GenerationRejected("Token exceeds the actual model vocabulary")
            if self.matcher is not None and not self.matcher.accept_token(token):
                raise GenerationRejected("Generated token violates the JSON grammar")
            self.tokens.append(token)

    def __call__(self, input_ids, scores):
        import torch
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Generation deadline reached between decoding steps")
        if tuple(scores.shape) != (1, self.vocab_size) or input_ids.shape[0] != 1:
            raise GenerationRejected("One sequence with the exact model vocabulary is required")
        if input_ids.shape[1] < self.prompt_length:
            raise GenerationRejected("Prompt length exceeds the generation prefix")
        tokens = [int(x) for x in input_ids[0, self.prompt_length:].tolist()]
        expected = 0 if self.invocations == 0 else 1
        if len(tokens) - len(self.tokens) != expected:
            raise GenerationRejected("A generation step bypassed or repeated the logits callback")
        self._consume(tokens)
        started = time.perf_counter()
        accepting = self.matcher.is_completed() if self.matcher is not None else None
        result = scores
        if self.matcher is not None:
            if self.matcher.is_terminated():
                raise GenerationRejected("Mask callback invoked after termination")
            key = (self.schema_digest, tuple(tokens))
            if self.mask_cache is not None and key in self.mask_cache:
                self.bitmask.copy_(self.mask_cache[key]); self.mask_cache_hits += 1
                self.mask_cache.move_to_end(key)
            else:
                self.matcher.fill_next_token_bitmask(self.bitmask)
                if self.mask_cache is not None:
                    self.mask_cache[key] = self.bitmask.clone()
                    while len(self.mask_cache) > 128:
                        self.mask_cache.popitem(last=False)
            result = scores.clone()
            self.xgr.apply_token_bitmask_inplace(result, self.bitmask.to(scores.device))
            if not torch.isfinite(result).any():
                raise GenerationRejected("No finite admissible token")
            self.mask_invocations += 1
        elapsed = time.perf_counter() - started
        self.mask_seconds += elapsed if self.matcher is not None else 0.0
        self.steps.append({"step": self.invocations, "prefix_tokens": len(tokens),
                           "json_accepting_before_sampling": accepting, "mask_applied": self.matcher is not None,
                           "callback_seconds": elapsed})
        self.invocations += 1
        return result

    def finalize(self, tokens, tokenizer):
        tokens = [int(x) for x in tokens]
        if self.invocations == 0 or len(tokens) != self.invocations or len(tokens) - len(self.tokens) != 1:
            raise GenerationRejected("Completion lacks exactly one callback for each emitted token")
        self._consume(tokens)
        if self.matcher is not None:
            if not self.matcher.is_completed():
                raise GenerationRejected("Generation ended before the JSON grammar accepted")
            raw_bytes = b"".join(self.info.decoded_vocab[t] for t in tokens if t not in self.stop_ids)
            text = raw_bytes.decode("utf-8", errors="strict")
            checker = self.xgr.GrammarMatcher(self.compiled, terminate_without_stop_token=True)
            if not checker.accept_string(raw_bytes) or not checker.is_completed():
                raise GenerationRejected("Independent final JSON grammar replay failed")
            return text
        return tokenizer.decode([t for t in tokens if t not in self.stop_ids],
                                skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def telemetry(self):
        return {"callback_invocations": self.invocations, "mask_invocations": self.mask_invocations,
                "mask_seconds": self.mask_seconds, "mask_cache_hits": self.mask_cache_hits,
                "steps": list(self.steps), "schema_sha256": self.schema_digest,
                "constraint_claim": "JSON syntax and fixed patch keys only" if self.matcher is not None else "none",
                "historical_mask_application": "instrumentation_not_independent_proof",
                "cross_call_kv_cache_reuse": False}


class MAPCodeEditingEngine:
    """Compatibility class name for the experimental likelihood-localized editor."""
    def __init__(self, model, tokenizer, model_id: str, *, config=None):
        self.model, self.tokenizer, self.model_id = model, tokenizer, model_id
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        for field in ("max_total_new_tokens", "max_new_tokens", "max_context_tokens", "max_generations"):
            if type(self.config[field]) is not int or self.config[field] <= 0:
                raise ValueError(f"Invalid {field}")
        if self.config["max_generations"] > 2:
            raise ValueError("At most one same-region retry is supported")
        if any(self.config[key] <= 0 for key in ("generation_timeout_seconds", "compiler_timeout_seconds")):
            raise ValueError("Positive timeout budgets are required")
        self.vocab_size = int(model.config.vocab_size)
        try:
            actual = int(model.get_output_embeddings().weight.shape[0])
        except AttributeError:
            actual = self.vocab_size
        if actual != self.vocab_size or actual <= 0:
            raise ValueError("Model config and actual output vocabulary must agree")
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        stops = list(eos) if isinstance(eos, (tuple, list)) else ([] if eos is None else [eos])
        if getattr(tokenizer, "eos_token_id", None) is not None:
            stops.append(tokenizer.eos_token_id)
        if not stops or any(type(t) is not int or not 0 <= t < self.vocab_size for t in stops):
            raise ValueError("Valid explicit EOS token IDs are required")
        self.stop_ids = sorted(set(stops))
        self.xgr = self.info = self.compiler = None
        self.compiled_cache, self.mask_cache = {}, OrderedDict()
        self.calls, self.used_tokens, self.deadline = [], 0, None

    def _sync(self):
        import torch
        device = getattr(self.model, "device", None)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)

    def _compile_schema(self, schema):
        if self.compiler is None:
            import xgrammar as xgr
            if version("xgrammar") != "0.2.9":
                raise GenerationRejected("This pilot requires xgrammar==0.2.9; no unconstrained fallback")
            self.xgr = xgr
            self.info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.vocab_size,
                                                        stop_token_ids=self.stop_ids)
            self.compiler = xgr.GrammarCompiler(self.info, max_threads=1)
        key = _digest(schema)
        hit = key in self.compiled_cache
        if not hit:
            self.compiled_cache[key] = self.compiler.compile_json_schema(
                schema, any_whitespace=False, indent=None, separators=(",", ":"), strict_mode=True,
                any_order=False)
        return self.compiled_cache[key], hit

    def build_chat_prompt(self, system_msg, user_msg):
        if not getattr(self.tokenizer, "chat_template", None):
            raise GenerationRejected("A pinned tokenizer chat template is required")
        return self.tokenizer.apply_chat_template([
            {"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True)

    def _prompt(self, original, instruction, method, region, feedback):
        if method == "likelihood_localized":
            shape = json.dumps({"replacements": {uid: "complete replacement source, including terminal newline" for uid in sorted(region)}})
            system = "Edit the requested Python artifact. Return exactly one JSON object with the supplied keys. No prose or Markdown."
            output = f"Output shape: {shape}\nRewrite every listed original unit, preserve its declaration identity, and include no additional units."
        elif method == "schema_full":
            system = "Edit the requested Python artifact. Return exactly one JSON object with key source and the complete source as its string value. No prose or Markdown."
            output = 'Output shape: {"source":"complete updated artifact"}'
        else:
            system = "Edit the requested Python artifact. Return only the complete updated source."
            output = "Preserve unrelated source exactly and make only changes needed by the instruction." if method == "preservation_prompt" else "Return the complete updated artifact."
        user = f"Instruction:\n{instruction}\nOriginal artifact:\n{original}\n{output}\n"
        if feedback:
            user += "Previous candidate diagnostics (same authorized region):\n" + json.dumps(feedback, ensure_ascii=False) + "\n"
        return self.build_chat_prompt(system, user)

    def _generate(self, prompt, schema):
        import torch
        call = {"prompt": prompt, "status": "started", "schema": schema,
                "schema_sha256": _digest(schema) if schema is not None else None,
                "token_mask_requested": schema is not None, "fallback_used": False}
        self.calls.append(call)
        started, processor, generation_started, accounted = time.perf_counter(), None, False, False
        cap = min(self.config["max_new_tokens"], self.config["max_total_new_tokens"] - self.used_tokens)
        try:
            if cap <= 0:
                raise BudgetExceeded("Aggregate output-token budget exhausted")
            token_start = time.perf_counter()
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            prompt_length = int(inputs["input_ids"].shape[1])
            call.update(input_tokens=prompt_length, max_new_tokens=cap,
                        tokenize_seconds=time.perf_counter()-token_start)
            if prompt_length + cap > self.config["max_context_tokens"]:
                raise BudgetExceeded("Context budget exceeded; no prompt truncation")
            inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
            compile_start = time.perf_counter()
            compiled, hit = self._compile_schema(schema) if schema is not None else (None, False)
            call.update(schema_compile_seconds=time.perf_counter()-compile_start, schema_cache_hit=hit)
            remaining_time = self.deadline - time.monotonic()
            if remaining_time <= 0:
                raise TimeoutError("Generation budget exhausted before model.generate")
            processor = TrackedLogitsProcessor(prompt_length=prompt_length, vocab_size=self.vocab_size,
                stop_ids=self.stop_ids, deadline=self.deadline, xgr=self.xgr, compiled=compiled,
                tokenizer_info=self.info, schema_digest=call["schema_sha256"], mask_cache=self.mask_cache)
            self._sync(); generate_start = time.perf_counter(); generation_started = True
            with torch.inference_mode():
                outputs = self.model.generate(**inputs, max_new_tokens=cap, max_time=remaining_time,
                    do_sample=False, num_beams=1, num_return_sequences=1, min_new_tokens=0,
                    eos_token_id=self.stop_ids, pad_token_id=self.stop_ids[0], forced_eos_token_id=None,
                    use_cache=True, logits_processor=[processor])
            self._sync(); call["generation_seconds"] = time.perf_counter()-generate_start
            ids = [int(x) for x in outputs[0, prompt_length:].tolist()]
            self.used_tokens += len(ids); accounted = True
            decode_start = time.perf_counter()
            call.update(output_token_ids=ids, output_tokens=len(ids),
                raw_output=self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                stopped_at_cap=len(ids) >= cap, terminated_with_eos=bool(ids and ids[-1] in self.stop_ids),
                time_budget_expired=time.monotonic() >= self.deadline)
            call["token_decode_seconds"] = time.perf_counter()-decode_start
            validation_start = time.perf_counter()
            try:
                text = processor.finalize(ids, self.tokenizer)
                if not call["terminated_with_eos"]:
                    raise GenerationRejected("Generation did not reach an explicit EOS within its budget")
                if schema is not None:
                    parse_schema_payload(text, schema)
                call.update(decoded_content=text, status="ok")
            finally:
                call["completion_validation_seconds"] = time.perf_counter()-validation_start
            return text
        except Exception as exc:
            if generation_started and not accounted:
                self.used_tokens += cap
                call.update(output_tokens=None, charged_generation_tokens=cap,
                            budget_accounting="conservative_full_cap_after_generation_exception")
                if processor is not None:
                    call["observed_partial_token_ids"] = list(processor.tokens)
            call.update(status="error", exception_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            if processor is not None:
                call["decoding"] = processor.telemetry()
            call["wall_seconds"] = time.perf_counter()-started

    def _analyze(self, source, domain, sqlite_db_path=None, sqlite_conn_factory=None):
        if domain == "python":
            return run_pyright_diagnostics(source, timeout_sec=self.config["compiler_timeout_seconds"])
        return run_sql_diagnostics(source, sqlite_db_path, sqlite_conn_factory)

    def run_method(self, orig_source, instruction, domain, method_name, lambda_penalty=.85,
                   sqlite_db_path=None, sqlite_conn_factory=None):
        if method_name not in METHODS:
            raise ValueError("Unknown experimental method; published-method aliases are not accepted")
        self.calls, self.used_tokens = [], 0
        started = time.perf_counter()
        self.deadline = time.monotonic() + self.config["generation_timeout_seconds"]
        row = {"method": method_name, "model_id": self.model_id, "status": "abstained", "accepted": False,
               "candidate": None, "edited_source": None, "active_units": [], "attempts": [],
               "localization": None, "compiler": None, "constraint_scope": "JSON syntax only; Python postvalidated",
               "scope_expansion": "disabled", "calls": self.calls,
               "generation_deadline_semantics": "best-effort checks between model steps; not an external wall watchdog"}
        region, schema, feedback, seen = set(), None, [], set()
        try:
            if domain != "python":
                raise GenerationRejected("This experimental pilot supports Python only")
            partition = partition_artifact(orig_source, domain)
            if getattr(partition, "status", None) != "PASS":
                row["reason"] = "Unsupported or ambiguous original partition"
                return row
            if method_name == "likelihood_localized":
                gate_prompt = self.build_chat_prompt("Edit the artifact according to the instruction.",
                    f"Instruction:\n{instruction}\nOriginal artifact:\n{orig_source}\nComplete edited source follows:\n")
                report = run_parallel_prefill_llr_gate(self.model, self.tokenizer, gate_prompt, partition,
                    lambda_penalty=lambda_penalty, max_context_tokens=self.config["max_context_tokens"])
                row["localization"] = report.to_dict()
                if report.status != "AVAILABLE":
                    row["reason"] = "Likelihood localizer unavailable: " + str(report.reason)
                    return row
                region = set(report.active_edit_units)
                if not region or not region <= set(partition.unit_by_id):
                    row["reason"] = "Likelihood heuristic selected no valid edit region"
                    return row
                schema = patch_schema(region)
            else:
                region = set(partition.unit_by_id)
                if method_name == "schema_full":
                    schema = source_schema()
            row["active_units"] = sorted(region)
            for attempt in range(1, self.config["max_generations"]+1):
                event = {"attempt": attempt, "authorized_units": sorted(region), "status": "started"}
                row["attempts"].append(event)
                try:
                    prompt = self._prompt(orig_source, instruction, method_name, region, feedback)
                    text = self._generate(prompt, schema)
                    text_hash = hashlib.sha256(text.encode()).hexdigest()
                    event["generation_sha256"] = text_hash
                    if text_hash in seen:
                        event["status"] = "repeated_generation"; row["reason"] = "Repeated generation"
                        break
                    seen.add(text_hash)
                    assembly_start = time.perf_counter()
                    if method_name == "likelihood_localized":
                        replacements = parse_schema_payload(text, schema)["replacements"]
                        candidate = assemble_replacements(partition, replacements, authorized_units=region)
                    elif method_name == "schema_full":
                        candidate = parse_schema_payload(text, schema)["source"]
                    else:
                        candidate = extract_code_from_response(text)
                    event.update(candidate=candidate, assembly_seconds=time.perf_counter()-assembly_start)
                    row["candidate"] = row["edited_source"] = candidate
                    analysis = self._analyze(candidate, domain, sqlite_db_path, sqlite_conn_factory)
                    analysis_dict = analysis.to_dict()
                    event["compiler"] = row["compiler"] = analysis_dict
                    if analysis.status == "UNKNOWN":
                        event["status"] = "analyzer_unknown"; row["reason"] = "Analyzer returned UNKNOWN"
                        break
                    if analysis.status == "PASS":
                        event["status"] = "accepted"
                        row.update(status="completed", accepted=True, reason=None)
                        break
                    if analysis.status != "VIOLATED":
                        raise GenerationRejected("Analyzer returned an unsupported status")
                    event["status"] = "candidate_rejected"
                    feedback = analysis_dict.get("diagnostics", [])
                    row["reason"] = "Candidate compiler checks failed"
                except (GenerationRejected, ValueError, SyntaxError, UnicodeError) as exc:
                    event.update(status="candidate_rejected", exception_type=type(exc).__name__, error=str(exc))
                    feedback = [{"category": "candidate_format_or_structure", "message": str(exc)}]
                    row["reason"] = str(exc)
                if self.used_tokens >= self.config["max_total_new_tokens"]:
                    row["reason"] = "Aggregate generation budget exhausted"
                    break
        except Exception as exc:
            row.update(status="timeout" if isinstance(exc, TimeoutError) else "failed",
                       reason=str(exc), exception_type=type(exc).__name__)
        finally:
            observed = sum(c.get("output_tokens") if c.get("output_tokens") is not None
                           else len(c.get("observed_partial_token_ids", [])) for c in self.calls)
            unknown = any(c.get("budget_accounting") == "conservative_full_cap_after_generation_exception" for c in self.calls)
            generation_input_tokens = sum(c.get("input_tokens", 0) for c in self.calls)
            localization = row.get("localization") or {}
            localizer_input_tokens = localization.get("total_input_tokens", 0)
            row.update(output_tokens=None if unknown else observed, observed_output_tokens=observed,
                       budget_charged_tokens=self.used_tokens, generated_tokens=None if unknown else observed,
                       input_tokens=generation_input_tokens+localizer_input_tokens,
                       generation_input_tokens=generation_input_tokens, localizer_input_tokens=localizer_input_tokens,
                       prefill_llr_ms=1000*(localization.get("prefill_seconds", 0)+localization.get("scoring_seconds", 0)),
                       compiler_check_ms=sum(e.get("compiler", {}).get("elapsed_ms", 0) for e in row["attempts"]),
                       mask_invocations=sum(c.get("decoding", {}).get("mask_invocations", 0) for c in self.calls),
                       xgrammar_active=any(c.get("decoding", {}).get("mask_invocations", 0)>0 for c in self.calls),
                       total_latency_ms=(time.perf_counter()-started)*1000,
                       decode_ms=sum(c.get("generation_seconds", 0) for c in self.calls)*1000,
                       total_units=len(partition.units) if "partition" in locals() else None,
                       compiler_unfrozen_units=[], causal_llr_unfrozen_units=[])
        return row


CodeEditingEngine = MAPCodeEditingEngine
