"""Matched masked/unmasked development diagnostic. No behavioral code execution.

Both arms use identical prompts, compact JSON envelopes, context/output caps,
explicit EOS and static Python acceptance checks. This is NOT an RQ4 experiment
on a Python grammar; the enforced language is JSON. Model loading and immutable
revision validation belong to the caller. Raw bytes/IDs are retained before
post-generation analysis, including rejected outputs.
"""
from __future__ import annotations
import base64
import hashlib
import time

from .constrained_decoder import (EditableHole, TokenConstraintContext,
    ScopeLockTokenConstraintProcessor, UnsupportedDecoding, DecodingRejected)


def format_envelope_prompt(tokenizer, source, instruction, hole=None):
    if not getattr(tokenizer, "chat_template", None):
        raise UnsupportedDecoding("A validated tokenizer chat template is required")
    target = "complete updated artifact" if hole is None or hole.whole_artifact else "complete existing unit " + hole.unit_ids[0]
    messages = [
        {"role": "system", "content": "Edit the Python source according to the instruction. Output exactly one compact JSON object with a single string field named source. No Markdown or explanation."},
        {"role": "user", "content": "Instruction:\n" + instruction + "\nOriginal source:\n" + source
         + '\nReturn {"source":"' + target + '"}. Encode source newlines as JSON escapes. Preserve the target declaration identity and its final newline.\n'},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def model_context(model, tokenizer):
    width = getattr(model.config, "vocab_size", None)
    if type(width) is not int or width <= 0:
        raise UnsupportedDecoding("Model output vocabulary width is unavailable")
    try:
        physical_width = int(model.get_output_embeddings().weight.shape[0])
    except (AttributeError, TypeError, IndexError) as exc:
        raise UnsupportedDecoding("Actual model output embedding width is unavailable") from exc
    if physical_width != width:
        raise UnsupportedDecoding("Model config differs from actual output vocabulary")
    stop = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stops = list(stop) if isinstance(stop, (tuple, list)) else ([] if stop is None else [stop])
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        stops.append(eos)
    if not stops or any(type(t) is not int or not 0 <= t < width for t in stops):
        raise UnsupportedDecoding("Explicit model/tokenizer EOS IDs are required")
    key = (id(tokenizer), width, tuple(sorted(set(stops))))
    if getattr(model, "_scopelock_context_key", None) != key:
        model._scopelock_context = TokenConstraintContext(tokenizer, width, key[2])
        model._scopelock_context_key = key
    return model._scopelock_context


class _Trace:
    def __init__(self, prompt_length, width, stops, deadline):
        self.prompt_length, self.width, self.stops, self.deadline = prompt_length, width, set(stops), deadline
        self.tokens, self.callbacks = [], 0
    def _consume(self, tokens):
        if tokens[:len(self.tokens)] != self.tokens:
            raise DecodingRejected("Generation changed its prior token prefix")
        for token in tokens[len(self.tokens):]:
            if not 0 <= token < self.width or (self.tokens and self.tokens[-1] in self.stops):
                raise DecodingRejected("Invalid token ID or continuation after EOS")
            self.tokens.append(token)
    def __call__(self, input_ids, scores):
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Generation deadline reached between model steps")
        if tuple(scores.shape) != (1, self.width) or input_ids.shape[0] != 1:
            raise DecodingRejected("Expected one sequence and the actual model vocabulary")
        tokens = [int(x) for x in input_ids[0, self.prompt_length:].tolist()]
        if len(tokens)-len(self.tokens) != (0 if self.callbacks == 0 else 1):
            raise DecodingRejected("A model step bypassed or repeated its tracing callback")
        self._consume(tokens); self.callbacks += 1
        return scores
    def finalize(self, ids):
        if not ids or len(ids) != self.callbacks or len(ids)-len(self.tokens) != 1:
            raise DecodingRejected("Missing per-step callback or empty generation")
        self._consume(ids)
        if ids[-1] not in self.stops:
            raise DecodingRejected("Generation exhausted its budget before explicit EOS")


def _sync(model):
    if str(getattr(model, "device", "")).startswith("cuda"):
        import torch
        torch.cuda.synchronize(model.device)


def generate_envelope_attempt(model, tokenizer, source, instruction, *, masked,
                              max_input_tokens, max_new_tokens,
                              generation_timeout_seconds=180.0, hole=None,
                              check_dependencies=True):
    """Return a JSON-safe accepted/rejected/unknown/error diagnostic record.

    `masked` is the only difference between matched FULL-source arms. `hole`
    is an optional internal localized-edit adapter; standalone callers omit it.
    Timing deadline is best effort between steps, not an external watchdog.
    """
    import torch
    record = {"status": "unknown", "source": None, "masked": bool(masked),
        "prompt_token_ids": [], "generated_token_ids": None, "generated_tokens": None,
        "mask_applications": 0, "callback_applications": 0, "raw_model_text": None,
        "raw_bytes_base64": None, "raw_bytes_captured_before_analysis": False,
        "constraints_during_generation": "JSON envelope" if masked else "none",
        "python_grammar_masking": False, "semantic_verification": "NOT_PERFORMED",
        "max_input_tokens": max_input_tokens, "max_new_tokens": max_new_tokens,
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
        "deadline_semantics": "best_effort_between_model_steps", "timings": {}}
    started, trace, processor, generation_started = time.perf_counter(), None, None, False
    deadline = time.monotonic()+generation_timeout_seconds
    try:
        if type(max_input_tokens) is not int or max_input_tokens <= 0 or type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("Positive integer input and output budgets are required")
        if hole is None:
            hole = EditableHole(0, (), "python", source, "", whole_artifact=True)
        if hole.domain != "python":
            raise UnsupportedDecoding("Only Python development decoding is validated")
        prompt = format_envelope_prompt(tokenizer, source, instruction, hole)
        record["prompt"] = prompt
        tokenized = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = [int(x) for x in tokenized["input_ids"][0].tolist()]
        record.update(prompt_token_ids=ids, prompt_tokens=len(ids))
        if len(ids) > max_input_tokens:
            raise DecodingRejected("Input exceeds budget; no truncation is permitted")
        model_limit = getattr(model.config, "max_position_embeddings", None)
        if isinstance(model_limit, int) and len(ids)+max_new_tokens > model_limit:
            raise DecodingRejected("Requested generation exceeds model context capacity")
        context_start = time.perf_counter()
        context = model_context(model, tokenizer)
        record["timings"]["context_and_grammar_seconds"] = time.perf_counter()-context_start
        inputs = {key: value.to(model.device) for key, value in tokenized.items()}
        trace = _Trace(len(ids), context.vocab_size, context.stop_ids, deadline)
        processors = [trace]
        if masked:
            processor = ScopeLockTokenConstraintProcessor(tokenizer, hole, len(ids), True, check_dependencies,
                model_vocab_size=context.vocab_size, context=context, deadline=deadline)
            processors.append(processor)
            if processor.locked_header is not None:
                record["constraints_during_generation"] = "JSON envelope and exact immutable single-line Python header"
        remaining_time = deadline-time.monotonic()
        if remaining_time <= 0:
            raise TimeoutError("Deadline expired before inference")
        _sync(model); gen_start = time.perf_counter(); generation_started = True
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, num_beams=1, num_return_sequences=1,
                max_new_tokens=max_new_tokens, min_new_tokens=0, max_time=remaining_time,
                eos_token_id=list(context.stop_ids), pad_token_id=context.stop_ids[0],
                forced_eos_token_id=None, use_cache=True, logits_processor=processors)
        _sync(model); record["timings"]["generation_seconds"] = time.perf_counter()-gen_start
        output = [int(x) for x in generated[0, len(ids):].tolist()]
        record.update(generated_token_ids=output, generated_tokens=len(output),
                      stopped_at_cap=len(output)>=max_new_tokens, explicit_eos=bool(output and output[-1] in context.stop_ids))
        capture_start = time.perf_counter()
        try:
            record["raw_model_text"] = tokenizer.decode(output, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        except Exception as exc:
            record["tokenizer_decode_error"] = type(exc).__name__ + ": " + str(exc)
        content_ids = [t for t in output if t not in context.stop_ids]
        if any(not 0 <= t < context.vocab_size or not context.info.decoded_vocab[t] for t in content_ids):
            raise DecodingRejected("Generation contains unsupported non-text or padded token IDs")
        data = b"".join(context.info.decoded_vocab[t] for t in content_ids)
        record.update(raw_bytes_base64=base64.b64encode(data).decode("ascii"),
                      raw_bytes_sha256=hashlib.sha256(data).hexdigest(), raw_bytes_captured_before_analysis=True)
        record["timings"]["capture_seconds"] = time.perf_counter()-capture_start
        analysis_start = time.perf_counter()
        try:
            trace.finalize(output)
            if processor is not None:
                result = processor.finalize(output)
                candidate, postchecks = result["source"], result["postchecks"]
            else:
                result = context.validate_envelope_bytes(data, hole, check_dependencies=check_dependencies)
                candidate, postchecks = result["source"], result["postchecks"]
            record.update(status="accepted", source=candidate, postchecks=postchecks)
        finally:
            record["timings"]["analysis_seconds"] = time.perf_counter()-analysis_start
    except Exception as exc:
        record.update(status="unknown" if isinstance(exc, UnsupportedDecoding) else "timeout" if isinstance(exc, TimeoutError)
                      else "rejected" if isinstance(exc, (DecodingRejected, UnicodeError, ValueError)) else "error",
                      error=str(exc), exception_type=type(exc).__name__)
        if generation_started and record["generated_token_ids"] is None:
            try:
                _sync(model)
                record["timings"]["generation_seconds"] = time.perf_counter()-gen_start
            except Exception as timing_exc:
                record["timings"]["generation_seconds"] = None
                record["timings"]["synchronization_error"] = type(timing_exc).__name__
            record.update(observed_partial_token_ids=list(trace.tokens) if trace else [],
                          charged_generation_tokens=max_new_tokens,
                          token_accounting="unknown_total_conservative_full_cap_charge")
    finally:
        record["callback_applications"] = trace.callbacks if trace else 0
        if processor is not None:
            record["mask_applications"] = processor.mask_applications
            record["mask_telemetry"] = processor.telemetry()
        record["timings"]["end_to_end_seconds"] = time.perf_counter()-started
    return record
