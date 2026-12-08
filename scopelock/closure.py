"""Automatic Minimal Edit-Region Discovery via Prompt-Delta Attribution and Signature-Adaptive Closure."""

from __future__ import annotations
import math
import re
from dataclasses import dataclass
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


def compute_signature_adaptive_closure(
    prompt_edit: str,
    pdg: ProgramDependenceGraph,
    seed_ratio_threshold: float = 0.72,
    draft_probes: Dict[str, str] | None = None,
    force_single_node_only: bool = False,
) -> AttributionResult:
    """Compute R* = mu R. S_0 U_{u in R : eta_hat(u)=1} Gamma_sig^+(u)."""
    scores = score_prompt_to_units(prompt_edit, pdg)
    if not scores:
        return AttributionResult({}, set(), set(), set(), set())

    best_uid = max(pdg.unit_order, key=lambda u: scores[u])
    if force_single_node_only:
        frozen = set(pdg.unit_order) - {best_uid}
        return AttributionResult(scores, {best_uid}, set(), {best_uid}, frozen)

    seeds = {best_uid}
    prompt_low = prompt_edit.lower()
    for uid in pdg.unit_order:
        short_name = uid.split(".")[-1].lower()
        if uid != best_uid and len(short_name) >= 4 and re.search(rf"\b{re.escape(short_name)}\b", prompt_low):
            seeds.add(uid)

    interface_mutating: Set[str] = set()
    closed_region: Set[str] = set(seeds)
    worklist = [u for u in pdg.unit_order if u in seeds]

    while worklist:
        u = worklist.pop(0)
        probe = draft_probes.get(u) if draft_probes else None
        if detect_interface_mutation(prompt_edit, u, pdg, draft_header_probe=probe):
            interface_mutating.add(u)
            for dep_v in pdg.dependents_of(u):
                if dep_v not in closed_region:
                    closed_region.add(dep_v)
                    # Every newly reached unit must be examined. Otherwise a
                    # static interface cue cannot propagate past one edge when
                    # no probe was supplied for the intermediate unit.
                    worklist.append(dep_v)

    frozen_units = set(pdg.unit_order) - closed_region
    return AttributionResult(
        unit_scores=scores,
        seed_units=seeds,
        interface_mutating_units=interface_mutating,
        closed_region=closed_region,
        frozen_units=frozen_units,
    )
