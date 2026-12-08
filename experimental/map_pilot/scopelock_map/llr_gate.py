"""Teacher-forced likelihood localization HEURISTIC for a reviewed pilot.

The score uses alternative-token probabilities along the original prefix. It
is not a semantic, minimality, MAP, or globally optimal copying certificate.
An ordinary unit boundary is not a prefix-free stop symbol; changing a unit
also changes the probability of its suffix. No local score here bounds that
global objective. EOF probability is diagnostic and never authorizes appending.

Full prompt plus source is tokenized once. A unit's scoring window may include
adjacent whitespace carried by its endpoint tokens, while its authorized AST
span remains unchanged. Tokens crossing another unit, the prompt, nonwhitespace
trivia, or ambiguous Unicode offsets produce explicit UNAVAILABLE results.
Logit normalization is chunked; no full float32 probability matrix is cloned.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from typing import Dict, List, Sequence, Set, Tuple
from .ast_units import PartitionedArtifact

SUPPORTED_WEIGHTS = ("unit", "per_token", "log_tokens")
PROBABILITY_LOG_TOLERANCE = 1e-6  # Validation tolerance for float32 normalization only.
BOUNDARY_POLICY = "unit_plus_adjacent_whitespace_token_window"


class AlignmentUnavailable(ValueError):
    """Exact teacher-forced token ownership could not be established."""


@dataclass(frozen=True)
class UnitLikelihoodDiagnostic:
    unit_id: str
    scoring_token_count: int
    sum_log_window_copy: float
    window_copy_probability: float
    window_copy_probability_underflow: bool
    divergence_score: float
    peak_token_margin: float
    header_peak_margin: float | None
    edit_threshold: float
    retain_heuristic: bool
    evidence_kind: str = "teacher_forced_likelihood_localization_heuristic"
    boundary_policy: str = "supplied_token_sequence_only"
    scoring_window: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LikelihoodLocalizationReport:
    status: str
    reason: str | None
    lambda_penalty: float
    weight_mode: str
    unit_diagnostics: Dict[str, UnitLikelihoodDiagnostic] = field(default_factory=dict)
    active_edit_units: Set[str] = field(default_factory=set)
    heuristic_retained_units: Set[str] = field(default_factory=set)
    eof_stop_probability: float | None = None
    eof_status: str = "UNAVAILABLE"
    prefill_forward_passes: int = 0
    prompt_tokens: int = 0
    source_tokens: int = 0
    total_input_tokens: int = 0
    prefill_seconds: float = 0.0
    scoring_seconds: float = 0.0
    evidence_kind: str = "teacher_forced_likelihood_localization_heuristic"
    boundary_policy: str = BOUNDARY_POLICY

    def to_dict(self) -> dict:
        value = asdict(self)
        value["active_edit_units"] = sorted(self.active_edit_units)
        value["heuristic_retained_units"] = sorted(self.heuristic_retained_units)
        return value


@dataclass
class PrefixRecheckReport:
    status: str
    reason: str | None
    newly_suggested_units: Set[str] = field(default_factory=set)
    post_report: LikelihoodLocalizationReport | None = None
    evidence_kind: str = "conditional_prefix_likelihood_heuristic"

    def to_dict(self) -> dict:
        return {"status": self.status, "reason": self.reason,
                "newly_suggested_units": sorted(self.newly_suggested_units),
                "post_report": self.post_report.to_dict() if self.post_report else None,
                "evidence_kind": self.evidence_kind}


def _validate_penalty(lambda_penalty: float, weight_mode: str) -> float:
    if isinstance(lambda_penalty, bool) or not isinstance(lambda_penalty, Real):
        raise ValueError("lambda_penalty must be a finite nonnegative real number")
    penalty = float(lambda_penalty)
    if not math.isfinite(penalty) or penalty < 0:
        raise ValueError("lambda_penalty must be finite and nonnegative")
    if weight_mode not in SUPPORTED_WEIGHTS:
        raise ValueError("Unsupported weight_mode; choose unit, per_token, or log_tokens")
    return penalty


def compute_likelihood_diagnostic(token_copy_logprobs: Sequence[float],
    token_alt_max_logprobs: Sequence[float], header_token_len: int | None,
    unit_id: str, lambda_penalty: float, weight_mode: str = "unit") -> UnitLikelihoodDiagnostic:
    """Heuristic from valid scoring-window log probabilities, not unit proof bounds.

    Alternative values are maxima over tokens OTHER than the observed token
    at the same prefix. Their mass plus copy mass must be at most one within
    the declared numerical validation tolerance. No scores are clamped. The
    caller records the exact expanded window; per_token/log_tokens weights use
    that window's actual token count, not an invented count for the AST span.
    """
    penalty = _validate_penalty(lambda_penalty, weight_mode)
    n = len(token_copy_logprobs)
    if n == 0 or len(token_alt_max_logprobs) != n:
        raise ValueError("Copy and alternative sequences must be nonempty and equal length")
    if not isinstance(unit_id, str) or not unit_id:
        raise ValueError("unit_id must be a nonempty string")
    if header_token_len is not None and (type(header_token_len) is not int or not 0 <= header_token_len <= n):
        raise ValueError("header_token_len must be None or an integer within the unit")
    copy, alternative = [], []
    for original, other in zip(token_copy_logprobs, token_alt_max_logprobs):
        if any(isinstance(v, bool) or not isinstance(v, Real) for v in (original, other)):
            raise ValueError("Log probabilities must be real numbers")
        a, b = float(original), float(other)
        if not math.isfinite(a) or not math.isfinite(b) or a > 0 or b > 0:
            raise ValueError("Log probabilities must be finite and nonpositive")
        high, low = max(a, b), min(a, b)
        if high + math.log1p(math.exp(low - high)) > PROBABILITY_LOG_TOLERANCE:
            raise ValueError("Copy plus alternative probability exceeds one")
        copy.append(a); alternative.append(b)
    try:
        sum_log_copy = math.fsum(copy)
    except OverflowError as exc:
        raise ValueError("Unit log likelihood is not representable as a finite float") from exc
    suffix, scores = 0.0, []
    for original, other in zip(reversed(copy), reversed(alternative)):
        suffix += original; scores.append(other - suffix)
    margins = [other - original for original, other in zip(copy, alternative)]
    if not all(math.isfinite(v) for v in [sum_log_copy, suffix, *scores, *margins]):
        raise ValueError("Likelihood diagnostics are not finite")
    weight = {"unit": 1.0, "per_token": float(n), "log_tokens": 1.0 + 0.25 * math.log(n)}[weight_mode]
    threshold = penalty * weight
    if not math.isfinite(threshold): raise ValueError("Weighted threshold is not finite")
    probability = math.exp(sum_log_copy)  # Underflow is reported, never clamped.
    score = max(scores)
    return UnitLikelihoodDiagnostic(unit_id, n, sum_log_copy, probability, probability == 0.0,
        score, max(margins), max(margins[:header_token_len]) if header_token_len else None,
        threshold, score < threshold)


def map_char_spans_to_token_indices(source_text: str, tokenizer: object) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Exact offsets for FULL prompt plus source; ambiguous alignments abstain.

    Offsets must cover the text contiguously, without overlaps or zero lengths;
    decoding must reconstruct it exactly. Byte-fallback tokens sharing Unicode
    offsets are conservatively unsupported. No decoded-prefix fallback exists.
    """
    if not isinstance(source_text, str): raise ValueError("Input text must be a string")
    if getattr(tokenizer, "is_fast", False) is not True:
        raise AlignmentUnavailable("A fast tokenizer with exact offsets is required")
    try:
        encoded = tokenizer(source_text, add_special_tokens=False, return_offsets_mapping=True,
                            return_attention_mask=False)
        ids, pairs = list(encoded["input_ids"]), list(encoded["offset_mapping"])
        if len(ids) != len(pairs) or any(type(token) is not int or token < 0 for token in ids):
            raise AlignmentUnavailable("Tokenizer IDs and offsets have incompatible shapes")
        offsets, cursor = [], 0
        for pair in pairs:
            if len(pair) != 2 or any(type(value) is not int for value in pair):
                raise AlignmentUnavailable("Offsets must be integer character spans")
            start, end = pair
            if start != cursor or not start < end <= len(source_text):
                raise AlignmentUnavailable("Offset gaps, overlap, zero-length spans, or Unicode ambiguity")
            offsets.append((start, end)); cursor = end
        if cursor != len(source_text): raise AlignmentUnavailable("Offsets do not cover the original input")
        reconstructed = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if reconstructed != source_text:
            raise AlignmentUnavailable("Tokenizer normalization prevents exact source reconstruction")
        return ids, offsets
    except AlignmentUnavailable:
        raise
    except Exception as exc:
        raise AlignmentUnavailable("Tokenizer could not provide verifiable offset alignment: " + type(exc).__name__) from exc


def _align_units(partition: PartitionedArtifact, prompt_boundary: int, offsets):
    if getattr(partition, "status", "PASS") != "PASS":
        raise AlignmentUnavailable("Original structural partition is unsupported")
    if not partition.units: raise AlignmentUnavailable("No supported structural units to score")
    source, last_end, seen, mapping = partition.source_text, 0, set(), {}
    for unit in partition.units:
        if (not isinstance(unit.unit_id, str) or not unit.unit_id or
            type(unit.start_char) is not int or type(unit.end_char) is not int or
            unit.unit_id in seen or not (last_end <= unit.start_char < unit.end_char <= len(source))):
            raise AlignmentUnavailable("Unit intervals must be ordered, unique and non-overlapping")
        if source[unit.start_char:unit.end_char] != unit.source_text:
            raise AlignmentUnavailable("Unit source text differs from its declared source interval")
        if type(unit.header_end_rel) is not int or not 0 <= unit.header_end_rel <= len(unit.source_text):
            raise AlignmentUnavailable("Invalid declared header interval")
        seen.add(unit.unit_id); last_end = unit.end_char
    for unit in partition.units:
        start, end = prompt_boundary + unit.start_char, prompt_boundary + unit.end_char
        indices = [j for j, (left, right) in enumerate(offsets) if right > start and left < end]
        if not indices: raise AlignmentUnavailable("A structural unit has no scoring tokens")
        window_start = offsets[indices[0]][0] - prompt_boundary
        window_end = offsets[indices[-1]][1] - prompt_boundary
        if window_start < 0 or window_end > len(source):
            raise AlignmentUnavailable("A scoring token crosses the prompt/source boundary")
        if any(other.unit_id != unit.unit_id and window_start < other.end_char and window_end > other.start_char
               for other in partition.units):
            raise AlignmentUnavailable("A scoring token crosses another structural-unit boundary")
        extra_prefix = source[window_start:unit.start_char]
        extra_suffix = source[unit.end_char:window_end]
        if any(text and not text.isspace() for text in (extra_prefix, extra_suffix)):
            raise AlignmentUnavailable("A scoring token crosses nonwhitespace protected trivia")
        if indices[0] == 0: raise AlignmentUnavailable("The first unit token has no preceding prompt token")
        header_end = start + unit.header_end_rel
        header_crossing = any(offsets[j][0] < header_end < offsets[j][1] for j in indices)
        header_count = None if header_crossing else sum(offsets[j][1] <= header_end for j in indices)
        window = {"authorized_source_chars": [unit.start_char, unit.end_char],
                  "scoring_source_chars": [window_start, window_end],
                  "scoring_full_text_chars": [window_start + prompt_boundary, window_end + prompt_boundary],
                  "full_text_token_indices": indices,
                  "extra_prefix_whitespace": extra_prefix, "extra_suffix_whitespace": extra_suffix,
                  "unit_source_character_count": unit.end_char - unit.start_char,
                  "unit_characters_covered": unit.end_char - unit.start_char,
                  "unit_character_coverage": 1.0, "authorized_span_unchanged": True,
                  "probability_scope": "expanded_scoring_window",
                  "header_alignment_status": "UNAVAILABLE" if header_crossing else "ALIGNED_WITH_WINDOW_PREFIX"}
        mapping[unit.unit_id] = indices, header_count, window
    return mapping


def _eos_ids(tokenizer, vocabulary_size: int) -> List[int]:
    """Only actual configured EOS IDs; fences and first subtokens are not EOS."""
    declared = getattr(tokenizer, "eos_token_id", None)
    if declared is None: return []
    values = declared if isinstance(declared, (tuple, list)) else [declared]
    if not values or any(type(value) is not int or not 0 <= value < vocabulary_size for value in values): return []
    return sorted(set(values))


def run_parallel_prefill_llr_gate(model: object, tokenizer: object, prompt_prefix_text: str,
    partition: PartitionedArtifact, lambda_penalty: float = 0.85, weight_mode: str = "unit",
    max_context_tokens: int = 8192, logit_chunk_size: int = 32) -> LikelihoodLocalizationReport:
    """One teacher-forced call, heuristic decisions, no fallback target or append.

    The model sees the exactly tokenized full prompt and source. Unavailable
    alignment/scoring yields no suggested region. Inputs are never truncated.
    """
    penalty = _validate_penalty(lambda_penalty, weight_mode)
    for value, name in ((max_context_tokens, "max_context_tokens"), (logit_chunk_size, "logit_chunk_size")):
        if type(value) is not int or value < 1: raise ValueError(name + " must be a positive integer")
    if not isinstance(prompt_prefix_text, str): raise ValueError("prompt_prefix_text must be a string")
    report = LikelihoodLocalizationReport("UNAVAILABLE", None, penalty, weight_mode)
    boundary = len(prompt_prefix_text)
    try:
        full_ids, offsets = map_char_spans_to_token_indices(prompt_prefix_text + partition.source_text, tokenizer)
        if not full_ids or boundary == 0: raise AlignmentUnavailable("A nonempty conditioning prompt is required")
        if any(start < boundary < end for start, end in offsets):
            raise AlignmentUnavailable("A token crosses the prompt/source boundary")
        mapping = _align_units(partition, boundary, offsets)
        prompt_count = sum(end <= boundary for _, end in offsets)
        if not 0 < prompt_count < len(full_ids): raise AlignmentUnavailable("Prompt/source token ownership is unavailable")
        report.prompt_tokens, report.source_tokens = prompt_count, len(full_ids) - prompt_count
        report.total_input_tokens = len(full_ids)
        if len(full_ids) > max_context_tokens:
            report.reason = "Input exceeds declared context budget; no truncation performed"
            return report
    except AlignmentUnavailable as exc:
        report.reason = str(exc)
        return report
    try:
        import torch
        device = model.device
        def synchronize():
            if str(device).startswith("cuda"): torch.cuda.synchronize(device)
        inputs = torch.tensor([full_ids], dtype=torch.long, device=device)
        synchronize(); started = time.perf_counter()
        report.prefill_forward_passes = 1
        with torch.inference_mode():
            outputs = model(input_ids=inputs, use_cache=False, return_dict=True)
        synchronize(); report.prefill_seconds = time.perf_counter() - started
        scoring_started = time.perf_counter()
        logits = outputs.logits
        if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != len(full_ids) or logits.shape[2] < 2:
            raise ValueError("Model did not return the required sequence/vocabulary logits")
        vocabulary_size = int(logits.shape[2])
        if any(token >= vocabulary_size for token in full_ids): raise ValueError("Tokenizer ID exceeds model vocabulary")
        copy_lps, alternative_lps = {}, {}
        for token_start in range(prompt_count, len(full_ids), logit_chunk_size):
            token_end = min(len(full_ids), token_start + logit_chunk_size)
            rows = logits[0, token_start - 1:token_end - 1].float()
            if not bool(torch.isfinite(rows).all().item()): raise ValueError("Non-finite model logits")
            normalizers = torch.logsumexp(rows, dim=-1)
            targets = torch.tensor(full_ids[token_start:token_end], dtype=torch.long, device=rows.device)
            target_values = rows.gather(1, targets[:, None]).squeeze(1)
            top_values, top_indices = rows.topk(2, dim=-1)
            alternative_values = torch.where(top_indices[:, 0] == targets, top_values[:, 1], top_values[:, 0])
            cp = (target_values - normalizers).double().cpu().tolist()
            alt = (alternative_values - normalizers).double().cpu().tolist()
            for index, original, other in zip(range(token_start, token_end), cp, alt):
                copy_lps[index], alternative_lps[index] = original, other
        tail = logits[0, -1].float()
        if not bool(torch.isfinite(tail).all().item()): raise ValueError("Non-finite EOF logits")
        stops = _eos_ids(tokenizer, vocabulary_size)
        if stops:
            log_stop_value = float((torch.logsumexp(tail[stops], dim=0) - torch.logsumexp(tail, dim=0)).item())
            if not math.isfinite(log_stop_value) or log_stop_value > 0: raise ValueError("Invalid EOS probability")
            report.eof_stop_probability = math.exp(log_stop_value)
            report.eof_status = "AVAILABLE_DIAGNOSTIC_ONLY"
        else:
            report.eof_status = "UNAVAILABLE_NO_VALID_EOS_ID"
        for unit in partition.units:
            indices, header_count, window = mapping[unit.unit_id]
            diagnostic = compute_likelihood_diagnostic([copy_lps[j] for j in indices],
                [alternative_lps[j] for j in indices], header_count, unit.unit_id, penalty, weight_mode)
            diagnostic = replace(diagnostic, boundary_policy=BOUNDARY_POLICY, scoring_window=window)
            report.unit_diagnostics[unit.unit_id] = diagnostic
            (report.heuristic_retained_units if diagnostic.retain_heuristic else report.active_edit_units).add(unit.unit_id)
        synchronize(); report.scoring_seconds = time.perf_counter() - scoring_started
        report.status = "AVAILABLE"
        return report
    except Exception as exc:
        report.status = "UNAVAILABLE"
        report.reason = "Likelihood scoring failed: " + type(exc).__name__ + ": " + str(exc)
        report.unit_diagnostics.clear(); report.active_edit_units.clear(); report.heuristic_retained_units.clear()
        return report


def reevaluate_downstream_frozen_units_llr(model: object, tokenizer: object, prompt_prefix_text: str,
    orig_partition: PartitionedArtifact, spliced_candidate_source: str,
    initial_report: LikelihoodLocalizationReport, currently_editable: Set[str],
    max_context_tokens: int = 8192, logit_chunk_size: int = 32) -> PrefixRecheckReport:
    """Suggest actual threshold crossings, never automatically expand permission.

    All protected units must remain unchanged. A downstream unit is suggested
    only when its score crosses from below to at-or-above its declared
    threshold; no arbitrary minimum score-shift constant is added.
    """
    from .ast_units import partition_artifact
    if initial_report.status != "AVAILABLE":
        return PrefixRecheckReport("UNAVAILABLE", "Initial likelihood report is unavailable")
    original_ids = [u.unit_id for u in orig_partition.units]
    if not set(currently_editable) <= set(original_ids):
        return PrefixRecheckReport("UNAVAILABLE", "Unknown editable unit identifier")
    if spliced_candidate_source == orig_partition.source_text:
        return PrefixRecheckReport("NOT_NEEDED", "Artifact is unchanged")
    try:
        candidate = partition_artifact(spliced_candidate_source, orig_partition.domain)
    except Exception as exc:
        return PrefixRecheckReport("UNAVAILABLE", "Candidate partition unavailable: " + type(exc).__name__)
    if [u.unit_id for u in candidate.units] != original_ids:
        return PrefixRecheckReport("UNAVAILABLE", "Candidate changed the supported unit partition")
    changed, original_cursor, candidate_cursor = [], 0, 0
    for index, (before, after) in enumerate(zip(orig_partition.units, candidate.units)):
        if orig_partition.source_text[original_cursor:before.start_char] != candidate.source_text[candidate_cursor:after.start_char]:
            return PrefixRecheckReport("UNAVAILABLE", "Protected source between structural units was changed")
        if before.source_text != after.source_text:
            if before.unit_id not in currently_editable:
                return PrefixRecheckReport("UNAVAILABLE", "Protected source unit was changed")
            changed.append(index)
        original_cursor, candidate_cursor = before.end_char, after.end_char
    if orig_partition.source_text[original_cursor:] != candidate.source_text[candidate_cursor:]:
        return PrefixRecheckReport("UNAVAILABLE", "Protected suffix or appended code was changed")
    if not changed:
        return PrefixRecheckReport("UNAVAILABLE", "Changes lie outside authorized structural units")
    downstream = {u.unit_id for u in orig_partition.units[min(changed) + 1:] if u.unit_id not in currently_editable}
    if not downstream: return PrefixRecheckReport("NOT_NEEDED", "No protected downstream units")
    post = run_parallel_prefill_llr_gate(model, tokenizer, prompt_prefix_text, candidate,
        lambda_penalty=initial_report.lambda_penalty, weight_mode=initial_report.weight_mode,
        max_context_tokens=max_context_tokens, logit_chunk_size=logit_chunk_size)
    if post.status != "AVAILABLE": return PrefixRecheckReport("UNAVAILABLE", post.reason, post_report=post)
    if not downstream <= set(initial_report.unit_diagnostics) or not downstream <= set(post.unit_diagnostics):
        return PrefixRecheckReport("UNAVAILABLE", "Downstream unit lacks comparable diagnostics", post_report=post)
    suggestions = {uid for uid in downstream
        if initial_report.unit_diagnostics[uid].divergence_score < initial_report.unit_diagnostics[uid].edit_threshold
        and post.unit_diagnostics[uid].divergence_score >= post.unit_diagnostics[uid].edit_threshold}
    return PrefixRecheckReport("AVAILABLE", None, suggestions, post)
