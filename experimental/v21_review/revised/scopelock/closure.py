"""Phase 1.2: Complete Fixed-Point SCC Worklist Closure with Confidence-Aware Attribution & Abstention."""

from __future__ import annotations
import math
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple
from .pdg import ActivationCondition, DependencyEdge, EdgeType, ProgramDependenceGraph


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "only", "update",
    "modify", "change", "edit", "keep", "preserve", "without", "touching", "other",
    "function", "query", "resource", "block", "code", "all", "should", "must", "use",
    "when", "where", "return", "value", "values", "please", "make", "ensure", "its",
}

# Strip explicit invariance clauses ("Leave compute_loyalty_tier unchanged", "without touching foo", "preserving bar")
# so protected units named in negative constraints are NEVER mistakenly added as mandatory edit seeds!
_INVARIANCE_UNIT_CLAUSE_Patterns = [
    re.compile(
        r"\b(?:leave|leaving|keep|keeping|preserve|preserving|without\s+(?:touching|modifying|altering|changing)|do\s+not\s+(?:touch|modify|alter|change))\b[^.;\n]*",
        re.IGNORECASE,
    ),
]

_NEGATED_INTERFACE_RE = re.compile(
    r"\b(without|keep|keeping|preserve|preserving|unchanged)\b[^.;,\n]{0,45}\b(signature|column\s+names?|attributes?|alias|parameters?|interface)\b",
    re.IGNORECASE,
)

_INTERFACE_CUE_PATTERNS = [
    re.compile(r"\b(add|introduce|accept|require|propagate|extend)\b[^.;,\n]{0,45}\b(parameter|argument|arg|column|field|attribute|key|input)\b", re.IGNORECASE),
    re.compile(r"\b(rename|re-alias|expose|rotate|migrate)\b[^.;,\n]{0,55}\b(column|field|key|parameter|identifier|subnet|group|alias|attribute|port)\b", re.IGNORECASE),
    re.compile(r"\b(update|adjust|fix)\b[^.;,\n]{0,35}\b(callers?|downstream|consumers?|references?|dependents?|call\s+sites?)\b", re.IGNORECASE),
]


def strip_invariance_clauses(prompt_edit: str) -> str:
    cleaned = prompt_edit
    for pat in _INVARIANCE_UNIT_CLAUSE_Patterns:
        cleaned = pat.sub(" ", cleaned)
    return cleaned


def tokenize_symbols_and_literals(text: str) -> List[str]:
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


@dataclass(frozen=True)
class InclusionReason:
    """Explicit provenance explaining why unit_id was added to editable region R."""
    unit_id: str
    is_seed: bool
    triggered_by: Optional[str]
    edge_type: str
    provenance: str
    witness_path: Tuple[Tuple[str, str, str], ...]
    confidence: float


@dataclass
class AttributionResult:
    """Output of fixed-point dependency closure (Level-A) with confidence & abstention diagnostics."""
    unit_scores: Dict[str, float]
    seed_confidences: Dict[str, float]
    overall_confidence: float
    abstained: bool
    abstention_reason: str
    seed_units: Set[str]
    interface_mutating_units: Set[str]
    closed_region: Set[str]
    frozen_units: Set[str]
    inclusion_reasons: Dict[str, InclusionReason] = field(default_factory=dict)
    fixed_point_iterations: int = 0


def score_prompt_to_units(prompt_edit: str, pdg: ProgramDependenceGraph) -> Dict[str, float]:
    """Declaration-weighted BM25 + literal + identifier attribution phi(u; I_Delta, Y_0)."""
    positive_prompt = strip_invariance_clauses(prompt_edit)
    q_tokens = tokenize_symbols_and_literals(positive_prompt)
    if not q_tokens or not pdg.unit_order:
        return {u: 0.0 for u in pdg.unit_order}

    unit_body_docs: Dict[str, List[str]] = {}
    unit_head_sets: Dict[str, Set[str]] = {}
    df: Dict[str, int] = {}
    n_units = max(1, len(pdg.unit_order))

    for uid in pdg.unit_order:
        u = pdg.units[uid]
        short_id = uid.split(":")[-1].split(".")[-1]
        head_toks = set(tokenize_symbols_and_literals(short_id))
        body_toks = tokenize_symbols_and_literals(u.source_text)
        unit_head_sets[uid] = head_toks
        unit_body_docs[uid] = body_toks
        for distinct_t in set(body_toks) | head_toks:
            df[distinct_t] = df.get(distinct_t, 0) + 1

    scores: Dict[str, float] = {}
    prompt_low = positive_prompt.lower()
    for uid in pdg.unit_order:
        doc_toks = unit_body_docs[uid]
        head_set = unit_head_sets[uid]
        tf_map: Dict[str, int] = {}
        for t in doc_toks:
            tf_map[t] = tf_map.get(t, 0) + 1
        doc_len = max(1, len(doc_toks))

        score = 0.0
        short_name = uid.split(":")[-1].split(".")[-1].lower()
        if len(short_name) >= 3 and re.search(rf"\b{re.escape(short_name)}\b", prompt_low):
            topo_bonus = 1.5 if pdg.dependents_of(uid) else 0.0
            score += 7.5 + topo_bonus

        for qt in q_tokens:
            tf = tf_map.get(qt, 0)
            in_head = qt in head_set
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
    draft_header_probe: Optional[str] = None,
) -> bool:
    """Disjunctive interface-mutation detector eta_hat(u) = eta_prompt(u) OR eta_probe(u)."""
    unit = pdg.units[unit_id]

    probe_mutated = False
    if draft_header_probe is not None:
        probe_mutated = draft_header_probe.strip() != unit.signature_repr.strip()

    cleaned_prompt = _NEGATED_INTERFACE_RE.sub(" ", strip_invariance_clauses(prompt_edit))
    prompt_mutated = False

    short_name = unit_id.split(":")[-1].split(".")[-1]
    m_call = re.search(rf"\b{re.escape(short_name)}\s*\(([^)]*)\)", cleaned_prompt)
    if m_call and unit.domain == "python" and unit.unit_kind == "function":
        prompt_args = [a.strip() for a in m_call.group(1).split(",") if a.strip()]
        if len(prompt_args) != len(unit.param_names):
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


def _edge_activates(
    edge: DependencyEdge,
    source_mutates_interface: bool,
    source_is_state_or_config: bool,
) -> bool:
    if edge.edge_type == EdgeType.TRANSITIVE or not edge.is_mandatory_on_activation:
        return False
    if edge.activation == ActivationCondition.CONSERVATIVE_UNKNOWN:
        return True
    if edge.activation in (ActivationCondition.ON_STATE_MUTATION, ActivationCondition.ON_CONFIG_KEY_CHANGE):
        return source_is_state_or_config or source_mutates_interface
    if edge.activation in (
        ActivationCondition.ON_SIGNATURE_CHANGE,
        ActivationCondition.ON_TYPE_CHANGE,
        ActivationCondition.ON_SCHEMA_COLUMN_CHANGE,
    ):
        return source_mutates_interface
    if edge.activation == ActivationCondition.ALWAYS:
        return True
    return False


def compute_signature_adaptive_closure(
    prompt_edit: str,
    pdg: ProgramDependenceGraph,
    seed_ratio_threshold: float = 0.72,
    min_confidence_score: float = 0.45,
    ambiguity_margin: float = 0.08,
    allow_abstain_on_ambiguous: bool = True,
    draft_probes: Optional[Dict[str, str]] = None,
    probe_callback: Optional[Callable[[str], Optional[str]]] = None,
    transitive_cascade_when_unprobed: bool = False,
    force_single_node_only: bool = False,
    conservative_all_edges: bool = False,
) -> AttributionResult:
    """Complete fixed-point worklist propagation supporting arbitrary depth, cycles, SCCs, and abstention."""
    if not 0.0 < seed_ratio_threshold <= 1.0:
        raise ValueError("seed_ratio_threshold must be in (0, 1]")
    scores = score_prompt_to_units(prompt_edit, pdg)
    if not scores:
        return AttributionResult({}, {}, 0.0, True, "Empty artifact PDG", set(), set(), set(), set())

    ranked = sorted(pdg.unit_order, key=lambda u: (-scores[u], pdg.unit_order.index(u)))
    best_uid = ranked[0]
    top_score = scores[best_uid]
    second_score = scores[ranked[1]] if len(ranked) > 1 else 0.0

    max_s = max(scores.values())
    exp_map = {u: math.exp(min(30.0, scores[u] - max_s)) for u in pdg.unit_order}
    denom = sum(exp_map.values()) or 1.0
    conf_map = {u: round(exp_map[u] / denom, 4) for u in pdg.unit_order}

    positive_prompt_low = strip_invariance_clauses(prompt_edit).lower()
    # Also remove explicit caller propagation clauses when identifying primary seed targets vs downstream callers
    seed_scan_low = re.sub(
        r"\band\s+update\s+(?:all\s+)?(?:downstream\s+)?(?:callers?|cte|consumers?)[^.;\n]*",
        " ",
        positive_prompt_low,
    )
    explicit_mentions: Set[str] = set()
    for uid in pdg.unit_order:
        short_name = uid.split(":")[-1].split(".")[-1].lower()
        if len(short_name) >= 3 and re.search(rf"\b{re.escape(short_name)}\b", seed_scan_low):
            explicit_mentions.add(uid)

    relative_gap = (top_score - second_score) / max(1e-6, top_score) if top_score > 0 else 0.0
    overall_conf = round(min(1.0, (top_score / 8.0) * 0.65 + conf_map[best_uid] * 0.35), 4)

    if allow_abstain_on_ambiguous or top_score <= 0:
        if top_score < min_confidence_score:
            return AttributionResult(
                unit_scores=scores,
                seed_confidences=conf_map,
                overall_confidence=overall_conf,
                abstained=True,
                abstention_reason=f"Top attribution score {top_score:.3f} < min threshold {min_confidence_score:.3f}",
                seed_units=set(),
                interface_mutating_units=set(),
                closed_region=set(),
                frozen_units=set(pdg.unit_order),
            )
        if len(ranked) > 1 and not explicit_mentions and relative_gap < ambiguity_margin:
            return AttributionResult(
                unit_scores=scores,
                seed_confidences=conf_map,
                overall_confidence=overall_conf,
                abstained=True,
                abstention_reason=(
                    f"Ambiguous target between '{ranked[0]}' ({top_score:.2f}) and "
                    f"'{ranked[1]}' ({second_score:.2f}); relative margin {relative_gap:.3f} < {ambiguity_margin:.3f}"
                ),
                seed_units=set(),
                interface_mutating_units=set(),
                closed_region=set(),
                frozen_units=set(pdg.unit_order),
            )

    if force_single_node_only:
        reason = InclusionReason(
            unit_id=best_uid,
            is_seed=True,
            triggered_by=None,
            edge_type="seed_top1",
            provenance=f"top1_score={top_score:.3f}",
            witness_path=(),
            confidence=conf_map[best_uid],
        )
        return AttributionResult(
            unit_scores=scores,
            seed_confidences=conf_map,
            overall_confidence=overall_conf,
            abstained=False,
            abstention_reason="",
            seed_units={best_uid},
            interface_mutating_units=set(),
            closed_region={best_uid},
            frozen_units=set(pdg.unit_order) - {best_uid},
            inclusion_reasons={best_uid: reason},
            fixed_point_iterations=1,
        )

    multi_target_cue = bool(
        re.search(r"\b(both|also|as\s+well\s+as|multiple|all\s+functions)\b", seed_scan_low)
    )
    seeds: Set[str] = {best_uid} | explicit_mentions
    if top_score > 0 and 0.0 < seed_ratio_threshold <= 1.0 and multi_target_cue:
        for uid in pdg.unit_order:
            if uid not in seeds and scores[uid] >= seed_ratio_threshold * top_score:
                seeds.add(uid)

    inclusion_reasons: Dict[str, InclusionReason] = {}
    seed_origin: Dict[str, str] = {}
    for s in sorted(seeds, key=lambda x: pdg.unit_order.index(x)):
        seed_origin[s] = s
        inclusion_reasons[s] = InclusionReason(
            unit_id=s,
            is_seed=True,
            triggered_by=None,
            edge_type="mandatory_seed",
            provenance="explicit_mention" if s in explicit_mentions else f"bm25_ratio>={seed_ratio_threshold}",
            witness_path=(),
            confidence=conf_map[s],
        )

    closed_region: Set[str] = set(seeds)
    interface_mutating: Set[str] = set()
    worklist = deque(u for u in pdg.unit_order if u in seeds)
    outgoing = {u: [] for u in pdg.unit_order}
    for edge in pdg.edges:
        if edge.source in outgoing and edge.edge_type != EdgeType.TRANSITIVE:
            outgoing[edge.source].append(edge)
    processed_states = set()
    processed_as_mutating: Set[str] = set()
    iterations = 0

    scc_map: Dict[str, Tuple[str, ...]] = {}
    for comp in pdg.sccs:
        for u in comp:
            scc_map[u] = comp

    while worklist:
        iterations += 1
        u = worklist.popleft()

        probe_val: Optional[str] = None
        if draft_probes is not None and u in draft_probes:
            probe_val = draft_probes[u]
        elif probe_callback is not None:
            probe_val = probe_callback(u)

        is_state_or_cfg = pdg.units[u].unit_kind in ("module_state", "variable") or bool(pdg.units[u].effects.writes_globals)
        if conservative_all_edges:
            u_mutates_sig = True
        elif u in seeds:
            u_mutates_sig = detect_interface_mutation(prompt_edit, u, pdg, draft_header_probe=probe_val)
        else:
            if probe_val is not None:
                u_mutates_sig = probe_val.strip() != pdg.units[u].signature_repr.strip()
            else:
                u_mutates_sig = transitive_cascade_when_unprobed

        state = (u, u_mutates_sig, is_state_or_cfg)
        if state in processed_states:
            continue
        processed_states.add(state)
        if u_mutates_sig:
            processed_as_mutating.add(u)
            interface_mutating.add(u)
        # ALWAYS, state/config and unresolved obligations must not be gated on
        # a function-signature prediction. Optional edges are not mandatory.
        for edge in outgoing[u]:
            dep_v = edge.target
            if dep_v == u or dep_v not in pdg.units:
                continue
            if conservative_all_edges or _edge_activates(edge, u_mutates_sig, is_state_or_cfg):
                if dep_v not in closed_region:
                    closed_region.add(dep_v)
                    root_seed = seed_origin.get(u, best_uid)
                    seed_origin[dep_v] = root_seed
                    inclusion_reasons[dep_v] = InclusionReason(
                        unit_id=dep_v, is_seed=False, triggered_by=u,
                        edge_type=edge.edge_type.value, provenance=edge.provenance,
                        witness_path=inclusion_reasons[u].witness_path + ((u, edge.edge_type.value, dep_v),),
                        confidence=round(inclusion_reasons[u].confidence * 0.95, 4))
                    worklist.append(dep_v)
                elif u_mutates_sig and dep_v not in processed_as_mutating:
                    if len(scc_map.get(dep_v, ())) > 1 and u in scc_map[dep_v] and dep_v not in worklist:
                        worklist.append(dep_v)

    unresolved = sorted(u for u in closed_region if
        pdg.units[u].effects.unresolved_references or pdg.units[u].effects.has_dynamic_reflection or
        pdg.units[u].effects.has_external_io_or_nondet or pdg.units[u].effects.mutates_input_aliases)
    unknown_edges = [e for e in pdg.edges if e.source in closed_region and (e.edge_type == EdgeType.UNKNOWN_UNRESOLVED or e.activation == ActivationCondition.CONSERVATIVE_UNKNOWN)]
    if unresolved or unknown_edges:
        return AttributionResult(scores, conf_map, overall_conf, True,
            "Unresolved dependencies/effects require additional context or contracts: " + ", ".join(unresolved or sorted({e.source for e in unknown_edges})),
            seeds, interface_mutating, closed_region, set(pdg.unit_order) - closed_region,
            inclusion_reasons, iterations)

    frozen_units = set(pdg.unit_order) - closed_region
    return AttributionResult(
        unit_scores=scores,
        seed_confidences=conf_map,
        overall_confidence=overall_conf,
        abstained=False,
        abstention_reason="",
        seed_units=seeds,
        interface_mutating_units=interface_mutating,
        closed_region=closed_region,
        frozen_units=frozen_units,
        inclusion_reasons=inclusion_reasons,
        fixed_point_iterations=iterations,
    )
