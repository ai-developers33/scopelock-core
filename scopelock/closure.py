"""Automatic Minimal Edit-Region Discovery via Prompt-Delta Attribution and Signature-Adaptive Closure."""

from __future__ import annotations
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Set
from .pdg import ProgramDependenceGraph


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "only", "update",
    "modify", "change", "edit", "keep", "preserve", "without", "touching", "other",
    "function", "query", "resource", "block", "code", "all", "should", "must", "use",
    "when", "where", "return", "value", "values", "please", "make", "ensure", "its",
}

_NEGATED_INTERFACE_RE = re.compile(
    r"\b(without|keep|keeping|preserve|preserving|unchanged)\b[^.;,\n]{0,45}\b(signature|column\s+names?|attributes?|alias|parameters?|interface)\b",
    re.IGNORECASE,
)

_INTERFACE_CUE_PATTERNS = [
    re.compile(r"\b(add|introduce|accept|require|propagate|extend)\b[^.;,\n]{0,45}\b(parameter|argument|arg|column|field|attribute|key|input)\b", re.IGNORECASE),
    re.compile(r"\b(rename|re-alias|expose|rotate|migrate)\b[^.;,\n]{0,55}\b(column|field|key|parameter|identifier|subnet|group|alias|attribute|port)\b", re.IGNORECASE),
    re.compile(r"\b(update|adjust|fix)\b[^.;,\n]{0,35}\b(callers?|downstream|consumers?|references?|dependents?|call\s+sites?)\b", re.IGNORECASE),
]


def _tokenize_symbols_and_literals(text: str) -> List[str]:
    raw = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*|\b\d+(?:\.\d+)?\b", text)
    tokens: List[str] = []
    for tok in raw:
        low = tok.lower()
        if low in _STOPWORDS:
            continue
        if len(low) >= 2:
            tokens.append(low)
        if not low[0].isdigit():
            parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok).lower().split("_")
            for p in parts:
                if len(p) >= 3 and p not in _STOPWORDS:
                    tokens.append(p)
    return tokens


@dataclass
class AttributionResult:
    """Output of Stage 2 seed discovery and least-fixed-point signature-adaptive closure."""
    unit_scores: Dict[str, float]
    seed_units: Set[str]
    interface_mutating_units: Set[str]
    closed_region: Set[str]
    frozen_units: Set[str]
    status: str = "OK"
    confidence: float = 0.0
    reasons: dict = field(default_factory=dict)
    unresolved_dependencies: tuple = ()
    abstention_reason: str | None = None


def score_prompt_to_units(prompt_edit: str, pdg: ProgramDependenceGraph) -> Dict[str, float]:
    """Compute IDF-weighted structural-lexical and literal attribution phi(u; I_Delta, Y_0) across units."""
    q_tokens = _tokenize_symbols_and_literals(prompt_edit)
    if not q_tokens:
        return {u: 0.0 for u in pdg.unit_order}

    unit_body_docs: Dict[str, List[str]] = {}
    unit_head_sets: Dict[str, Set[str]] = {}
    df: Dict[str, int] = {}
    n_units = max(1, len(pdg.unit_order))

    for uid in pdg.unit_order:
        u = pdg.units[uid]
        head_toks = set(_tokenize_symbols_and_literals(u.unit_id))
        body_toks = _tokenize_symbols_and_literals(u.source_text)
        unit_head_sets[uid] = head_toks
        unit_body_docs[uid] = body_toks
        for distinct_t in set(body_toks) | head_toks:
            df[distinct_t] = df.get(distinct_t, 0) + 1

    scores: Dict[str, float] = {}
    prompt_low = prompt_edit.lower()
    for uid in pdg.unit_order:
        doc_toks = unit_body_docs[uid]
        head_set = unit_head_sets[uid]
        tf_map: Dict[str, int] = {}
        for t in doc_toks:
            tf_map[t] = tf_map.get(t, 0) + 1
        doc_len = max(1, len(doc_toks))

        score = 0.0
        short_name = uid.split(".")[-1].lower()
        if re.search(rf"\b{re.escape(short_name)}\b", prompt_low):
            topo_bonus = 1.5 if pdg.dependents_of(uid) else 0.0
            score += 7.5 + topo_bonus

        for qt in q_tokens:
            tf = tf_map.get(qt, 0)
            in_head = (qt in head_set)
            if tf > 0 or in_head:
                idf = math.log(1.0 + (n_units - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                bm25_term = (max(1, tf) * 2.2) / (max(1, tf) + 1.2 * (0.35 + 0.65 * (doc_len / 45.0)))
                head_mult = 2.1 if in_head else 1.0
                lit_mult = 1.6 if qt[0].isdigit() else 1.0
                score += idf * bm25_term * head_mult * lit_mult
        scores[uid] = round(score, 6)
    return scores


def detect_interface_mutation(
    prompt_edit: str,
    unit_id: str,
    pdg: ProgramDependenceGraph,
    draft_header_probe: str | None = None,
) -> bool:
    """Disjunctive interface-mutation detector eta_hat(u) = eta_prompt(u) OR eta_probe(u)."""
    unit = pdg.units[unit_id]

    # 1. Compare a normalized interface probe when supplied by the caller.
    probe_mutated = False
    if draft_header_probe is not None:
        probe_mutated = (draft_header_probe.strip() != unit.signature_repr.strip())

    # 2. Check static prompt-intent lexical/arity cues (respecting explicit invariance clauses)
    cleaned_prompt = _NEGATED_INTERFACE_RE.sub(" ", prompt_edit)
    prompt_mutated = False

    short_name = unit_id.split(".")[-1]
    m_call = re.search(rf"\b{re.escape(short_name)}\s*\(([^)]*)\)", cleaned_prompt)
    if m_call and unit.domain == "python":
        prompt_args = [a.strip() for a in m_call.group(1).split(",") if a.strip()]
        orig_arg_part = unit.signature_repr.split("(")[1].split(";")[0]
        orig_args = [a.strip() for a in orig_arg_part.split(",") if a.strip()]
        if len(prompt_args) != len(orig_args):
            prompt_mutated = True

    if not prompt_mutated:
        for pat in _INTERFACE_CUE_PATTERNS:
            if pat.search(cleaned_prompt):
                prompt_mutated = True
                break

    if not prompt_mutated:
        for sym in unit.exported_symbols[1:]:
            short_sym = sym.split(".")[-1].lower()
            if short_sym in cleaned_prompt.lower() and re.search(
                r"\b(rename|re-alias|replace|drop|remove|migrate)\b", cleaned_prompt, re.IGNORECASE
            ):
                prompt_mutated = True
                break

    return probe_mutated or prompt_mutated


def _protected_targets(prompt, pdg):
    protected = set()
    for uid in pdg.unit_order:
        name = uid.split('.')[-1]
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        negative = r"(?:preserve|keep|leave|do not (?:change|edit|modify|touch)|without (?:changing|editing|modifying|touching))\s+(?:the\s+)?(?:function\s+)?"
        if re.search(negative + pattern, prompt, re.I): protected.add(uid)
    return protected


def _explicit_targets(prompt, pdg):
    requested = set()
    protected = _protected_targets(prompt, pdg)
    # Named objects in an edit clause are targets; names used after a purpose
    # phrase ("alpha to call beta") are dependencies, not automatically targets.
    action = r"\b(?:edit|update|modify|change|optimize|adjust|fix|rewrite|refactor|extend|improve|adapt|rename|add|introduce|incorporate)\b"
    segments = []
    for clause in re.split(r"[.;\n]", prompt):
        for match in re.finditer(action, clause, re.I):
            segment = clause[match.end():]
            segment = re.split(r"\b(?:to (?:call|use|invoke|return|compute|calculate)|using|without|while|so that|because)\b", segment, maxsplit=1, flags=re.I)[0]
            segments.append(segment)
        context = re.match(r"\s*In\s+([^,]+),", clause, re.I)
        if context and re.search(action, clause, re.I): segments.append(context.group(1))
    for uid in pdg.unit_order:
        if uid in protected: continue
        name = uid.split('.')[-1]
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
        if any(re.search(pattern, segment, re.I) for segment in segments): requested.add(uid)
    return requested


def attribute_edit_seeds(prompt_edit, pdg, seed_ratio_threshold=0.72, explicit_targets=None):
    """Heuristic confidence is a score margin, not a calibrated probability.

    The threshold determines competing near-best lexical matches. Without an
    explicit named target, more than one such match causes abstention.
    """
    if not 0 < seed_ratio_threshold <= 1:
        raise ValueError('seed_ratio_threshold must be in (0,1]')
    scores = score_prompt_to_units(prompt_edit, pdg)
    protected = _protected_targets(prompt_edit, pdg)
    named = set(explicit_targets) if explicit_targets is not None else _explicit_targets(prompt_edit, pdg)
    if not named <= pdg.units.keys():
        raise ValueError('Explicit target is not an artifact unit')
    if named & protected:
        return scores, set(), 0.0, {}, 'Explicit targets conflict with protected-unit instructions'
    if named:
        return scores, named, 1.0, {u: {'kind': 'explicit_target', 'reason': 'Explicitly named requested edit target'} for u in named}, None
    ranked = sorted((u for u in scores if u not in protected), key=lambda u: (-scores[u], u))
    if not ranked or scores[ranked[0]] <= 0:
        return scores, set(), 0.0, {}, 'No attributable edit target; provide explicit unit identifiers'
    top = scores[ranked[0]]
    contenders = [u for u in ranked if scores[u] >= top * seed_ratio_threshold]
    second = scores[ranked[1]] if len(ranked) > 1 else 0.0
    confidence = (top - second) / top
    if len(contenders) > 1:
        return scores, set(), confidence, {}, 'Ambiguous lexical targets: ' + ', '.join(contenders)
    return scores, {ranked[0]}, confidence, {ranked[0]: {'kind': 'lexical_attribution', 'score': top, 'margin': confidence}}, None


def compute_signature_adaptive_closure(
    prompt_edit: str, pdg: ProgramDependenceGraph, seed_ratio_threshold: float = 0.72,
    draft_probes: Dict[str, str] | None = None, force_single_node_only: bool = False,
    explicit_targets=None, unknown_policy='abstain',
) -> AttributionResult:
    """Legacy signature heuristic with complete worklist propagation.

    This is not a semantic necessity proof. V2 optimization uses
    build_dependency_model and checked repair constraints. Predictions are
    recorded as such and cannot discharge an unresolved dependency.
    """
    if unknown_policy not in {'abstain', 'conservative'}:
        raise ValueError('unknown_policy must be abstain or conservative')
    scores, seeds, confidence, reasons, ambiguity = attribute_edit_seeds(
        prompt_edit, pdg, seed_ratio_threshold, explicit_targets)
    if force_single_node_only and scores:
        seeds = {min(scores, key=lambda u: (-scores[u], u))}
        ambiguity = None
        reasons = {next(iter(seeds)): {'kind': 'single_node_ablation'}}
    unknown = tuple(e.to_dict() for e in pdg.unresolved_dependencies)
    if ambiguity or (unknown and unknown_policy == 'abstain'):
        return AttributionResult(scores, seeds, set(), set(), set(pdg.units), 'ABSTAINED', confidence,
                                 reasons, unknown, ambiguity or 'Unresolved dependencies require additional context/contracts')
    if unknown:
        region = set(pdg.units)
        for uid in region - seeds:
            reasons[uid] = {'kind': 'conservative_unknown', 'reason': 'Unlock all internal units; external preservation remains UNKNOWN'}
        return AttributionResult(scores, seeds, set(), region, set(), 'UNKNOWN_DEPENDENCIES', confidence, reasons, unknown)
    if force_single_node_only:
        return AttributionResult(scores, seeds, set(), set(seeds), set(pdg.units) - seeds,
                                 confidence=confidence, reasons=reasons)
    interface_mutating, region = set(), set(seeds)
    worklist = deque(sorted(seeds))
    while worklist:
        uid = worklist.popleft()
        probe = (draft_probes or {}).get(uid)
        if detect_interface_mutation(prompt_edit, uid, pdg, draft_header_probe=probe):
            interface_mutating.add(uid)
            for dependent in sorted(pdg.dependents_of(uid)):
                if dependent not in region:
                    region.add(dependent); worklist.append(dependent)
                    reasons[dependent] = {'kind': 'predicted_interface_dependency', 'parent': uid,
                                          'probe_used': probe is not None,
                                          'reason': 'Dependent of a unit with a predicted interface change; not proven necessary'}
    return AttributionResult(scores, seeds, interface_mutating, region, set(pdg.units) - region,
                             confidence=confidence, reasons=reasons)


def build_dependency_model(pdg, seeds, conditions=None, costs=None, unknown_policy='abstain'):
    """Map declared dependency obligations to the finite repair optimizer.

    Missing activation facts are conservatively active. An explicit False is a
    caller-declared assumption and must be justified by the certificate's contract
    evidence; this function does not infer semantic inactivity from an LLM probe.
    """
    from .dependency_constraints import FiniteRepairModel, MandatoryObligation
    if unknown_policy not in {'abstain', 'conservative'}:
        raise ValueError('Unknown dependency policy')
    if pdg.unresolved_dependencies and unknown_policy == 'abstain':
        raise ValueError('Unresolved dependencies: additional context/contracts required')
    seeds = set(seeds)
    if not seeds <= pdg.units.keys(): raise ValueError('Unknown edit seed')
    conditions = dict(conditions or {})
    if any(not isinstance(v, bool) for v in conditions.values()):
        raise ValueError('Activation facts must be explicit booleans')
    obligations = tuple(MandatoryObligation(e.edge_id, e.source, e.target,
        active=conditions.get(e.activation_condition, True), provenance=e.provenance,
        activation_condition=e.activation_condition) for e in pdg.edges if e.resolved and e.mandatory)
    assumptions = list(pdg.assumptions)
    assumptions.extend('Declared inactive dependency condition: ' + k for k, v in sorted(conditions.items()) if not v)
    if pdg.unresolved_dependencies:
        seeds = set(pdg.units)
        assumptions.append('Unresolved external dependencies remain UNKNOWN despite unlocking all internal units')
    default_costs = {'source_bytes': {u: len(v.source_text.encode('utf-8')) for u, v in pdg.units.items()}}
    default_costs.update(costs or {})
    return FiniteRepairModel(units=tuple(sorted(pdg.units)), seeds=tuple(sorted(seeds)),
        mandatory=obligations, repairs=(), costs=default_costs, graph_digest=pdg.digest(), assumptions=tuple(assumptions))
