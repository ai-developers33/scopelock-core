"""Finite mode/region optimization with hard permission and protection constraints.

This is a numerical permission model, not a semantic equivalence proof. All
mandatory seeds remain mandatory. The available modes are hypotheses whose
realizations require independent candidate verification. The legacy objective
names select vertex weights; the optimized scalar additionally includes lexical
adapter/header and boundary proxies. It is not a measured inference/RVC cost or
a literal count of edited units/tokens/bytes. See objective_definition in evidence.

The previous generated diamond inequalities were implied by existing propagation
constraints and have been removed. No non-submodularity or semantic coupling
novelty is inferred from those redundant inequalities. Solver bounds alone do
not constitute independently checkable optimality certificates: larger results
are FEASIBLE; exhaustive small-model checks support only finite-model optimality.
"""

from __future__ import annotations
import ast
import itertools
import re
from dataclasses import dataclass
from collections import deque
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pdg import ActivationCondition, EdgeType, ProgramDependenceGraph
from .closure import _edge_activates
from .trusted_vc import extract_consumer_call_projections


class CostObjective(str, Enum):
    """Vertex weight choices used in the explicitly augmented proxy objective."""
    UNIT_COUNT = "unit_count"
    SOURCE_TOKENS = "source_tokens"
    SOURCE_BYTES = "source_bytes"
    RISK_WEIGHTED = "risk_weighted"
    CRITICALITY_WEIGHTED = "criticality_weighted"


class RepairStrategy(str, Enum):
    """Active repair modes for an edited producer unit `u in R`."""
    PROPAGATE_CALLERS = "propagate_callers"
    COMPATIBLE_ADAPTER = "compatible_adapter"
    PRESERVE_INTERFACE = "preserve_interface"


_PROTECT_CLAUSE_PATTERNS = [
    re.compile(
        r"\b(?:leave|leaving|keep|keeping|preserve|preserving|without\s+(?:touching|modifying|altering|changing)|do\s+not\s+(?:touch|modify|alter|change))\b([^.;\n]*)",
        re.IGNORECASE,
    ),
]


def extract_explicit_protected_sinks(prompt_edit: str, pdg: ProgramDependenceGraph) -> Set[str]:
    """Identify units explicitly designated as observation-invariant in `I_Delta` (`O_protect`)."""
    protected: Set[str] = set()
    for pat in _PROTECT_CLAUSE_PATTERNS:
        for m in pat.finditer(prompt_edit):
            clause = m.group(1).lower()
            for uid in pdg.unit_order:
                short = uid.split(":")[-1].split(".")[-1].lower()
                if len(short) >= 3 and re.search(rf"\b{re.escape(short)}\b", clause):
                    protected.add(uid)
                tokens = [t for t in short.split("_") if len(t) >= 4 and not t.isdigit()]
                if tokens and all((t in clause or (t + "s") in clause) for t in tokens):
                    protected.add(uid)
    return protected


@dataclass(frozen=True)
class MinimalityCertificateEvidence:
    """Evidence for a finite permission model; semantic validity is checked separately."""
    level: str                    # 'LEVEL_A_LFP' | 'LEVEL_B_COUPLED_SEMANTIC_CUT'
    certification_status: str     # 'CERTIFIED_OPTIMAL' | 'FEASIBLE' | 'INFEASIBLE_PROTECTED_CONFLICT'
    solver_backend: str
    objective_name: str
    achieved_cost: float
    conservative_lfp_cost: float
    mandatory_seeds: Tuple[str, ...]
    disjunctive_seed_clauses: Tuple[Tuple[str, ...], ...]
    protected_sinks: Tuple[str, ...]
    refuted_cut_modes: Tuple[Tuple[str, str, str], ...]
    cut_boundary_edges: Tuple[Tuple[str, str, str], ...]
    selected_units: Tuple[str, ...]
    chosen_strategies: Dict[str, str]
    rejected_alternatives: Tuple[Dict[str, object], ...]
    witness_paths: Dict[str, List[Tuple[str, str, str]]]
    exhaustive_feasible_count: Optional[int]
    strict_lower_bound_cost: float
    graph_digest: str
    infeasibility_reason: str = ""
    solver_status: Optional[int] = None
    solver_message: str = ""

    @property
    def is_feasible(self) -> bool:
        return self.certification_status in {"CERTIFIED_OPTIMAL", "FEASIBLE"}

    def to_dict(self) -> Dict[str, object]:
        return {
            "level": self.level,
            "certification_status": self.certification_status,
            "solver_backend": self.solver_backend,
            "objective_name": self.objective_name.value if isinstance(self.objective_name, CostObjective) else self.objective_name,
            "achieved_cost": round(self.achieved_cost, 6),
            "conservative_lfp_cost": round(self.conservative_lfp_cost, 6),
            "mandatory_seeds": list(self.mandatory_seeds),
            "disjunctive_seed_clauses": [list(c) for c in self.disjunctive_seed_clauses],
            "protected_sinks": list(self.protected_sinks),
            "refuted_cut_modes": [list(t) for t in self.refuted_cut_modes],
            "cut_boundary_edges": [list(e) for e in self.cut_boundary_edges],
            "selected_units": list(self.selected_units),
            "chosen_strategies": dict(self.chosen_strategies),
            "rejected_alternatives": list(self.rejected_alternatives),
            "witness_paths": {k: [list(step) for step in v] for k, v in self.witness_paths.items()},
            "exhaustive_feasible_count": self.exhaustive_feasible_count,
            "strict_lower_bound_cost": round(self.strict_lower_bound_cost, 6),
            "graph_digest": self.graph_digest,
            "infeasibility_reason": self.infeasibility_reason,
            "solver_status": self.solver_status,
            "solver_message": self.solver_message,
            "objective_definition": {
                "scope": "declared_finite_permission_model",
                "formula": "sum(vertex_weight + stable_index_epsilon)" if self.level == "LEVEL_A_LFP" else "sum(vertex_weight + stable_index_epsilon) + sum(adapter_header_proxy) + sum(active_boundary_proxy)",
                "token_measure": "lexical_regex_estimate_not_model_tokenizer",
                "boundary_measure": "fanout_normalized_lexical_reference_proxy_not_measured_RVC_runtime",
                "tie_policy": "lexicographic_region_then_mode_on_small_enumerated_models; solver_selected_on_larger_models",
                "semantic_optimality_claim": False,
            },
        }


def compute_unit_costs(pdg: ProgramDependenceGraph, objective: CostObjective) -> Dict[str, float]:
    """Compute positive vertex proxy weights, including a small stable index bias.

    The additive bias is not a lexicographic tie-break; small models apply an
    explicit lexicographic tie-break after exhaustive enumeration.
    """
    n = max(1, len(pdg.unit_order))
    costs: Dict[str, float] = {}
    for idx, uid in enumerate(pdg.unit_order):
        u = pdg.units[uid]
        tie_eps = 1e-5 * (idx + 1) / n
        if objective == CostObjective.UNIT_COUNT:
            base = 1.0
        elif objective == CostObjective.SOURCE_TOKENS:
            base = float(max(1, u.token_estimate))
        elif objective == CostObjective.SOURCE_BYTES:
            base = float(max(1, len(u.source_text.encode("utf-8"))))
        elif objective == CostObjective.RISK_WEIGHTED:
            base = float(u.risk_weight) * max(1.0, u.token_estimate / 25.0)
        elif objective == CostObjective.CRITICALITY_WEIGHTED:
            reach_cnt = len(pdg.reachable_from({uid})) - 1
            in_deg = len(pdg.incoming_edges(uid))
            base = 1.0 + 1.5 * reach_cnt + 0.5 * in_deg
        else:
            base = 1.0
        costs[uid] = round(base + tie_eps, 8)
    return costs


def compute_exact_header_and_edge_costs(
    pdg: ProgramDependenceGraph,
    objective: CostObjective,
) -> Tuple[Dict[str, float], Dict[Tuple[str, str], float]]:
    """Return legacy lexical header/reference proxies (name retained for API compatibility).

    The first physical source line is a header proxy; it is not an exact AST
    signature measurement for decorated/multiline definitions. Boundary weights
    are deterministic source heuristics, not measured verification cost.
    """
    sigma: Dict[str, float] = {}
    rho: Dict[Tuple[str, str], float] = {}

    for uid in pdg.unit_order:
        u = pdg.units[uid]
        hdr_line = u.source_text.splitlines()[0] if u.source_text else uid
        hdr_toks = max(1, len(re.findall(r"\w+|[^\s\w]", hdr_line)))
        tot_toks = max(1, u.token_estimate)
        hdr_bytes = max(1, len(hdr_line.encode("utf-8")))
        tot_bytes = max(1, len(u.source_text.encode("utf-8")))

        if objective == CostObjective.SOURCE_TOKENS:
            sigma[uid] = float(hdr_toks)
        elif objective == CostObjective.SOURCE_BYTES:
            sigma[uid] = float(hdr_bytes)
        elif objective == CostObjective.UNIT_COUNT:
            sigma[uid] = round(min(0.95, hdr_toks / float(tot_toks + hdr_toks)), 8)
        elif objective == CostObjective.RISK_WEIGHTED:
            sigma[uid] = round(float(u.risk_weight) * (hdr_toks / 25.0), 8)
        else:
            sigma[uid] = round(hdr_toks / float(tot_toks + hdr_toks), 8)

    # Directed edge pairs
    pairs = {(e.source, e.target) for e in pdg.edges if e.source != e.target and e.edge_type != EdgeType.TRANSITIVE}
    for u, v in sorted(pairs):
        v_obj = pdg.units[v]
        # Count call-site / symbol reference tokens inside consumer v
        short_u = u.split(":")[-1].split(".")[-1]
        ref_matches = list(re.finditer(rf"\b{re.escape(short_u)}\b(?:\s*\([^)]*\))?", v_obj.source_text))
        ref_txt = " ".join(m.group(0) for m in ref_matches) if ref_matches else short_u
        ref_toks = max(1, len(re.findall(r"\w+|[^\s\w]", ref_txt)))
        ref_bytes = max(1, len(ref_txt.encode("utf-8")))
        v_tot_toks = max(1, v_obj.token_estimate)

        if objective == CostObjective.SOURCE_TOKENS:
            # RVC verification overhead per cut edge scales sub-unitly with call projection tokens
            rho[(u, v)] = round(float(ref_toks) / float(max(2, len(pdg.dependents_of(u)) + 1)), 8)
        elif objective == CostObjective.SOURCE_BYTES:
            rho[(u, v)] = round(float(ref_bytes) / float(max(2, len(pdg.dependents_of(u)) + 1)), 8)
        else:
            rho[(u, v)] = round(ref_toks / float(v_tot_toks * max(2, len(pdg.dependents_of(u)) + 1)), 8)

    return sigma, rho


def _build_disjunctive_seed_clauses_and_compatibility(
    pdg: ProgramDependenceGraph,
    candidate_seeds: Set[str],
    interface_mutating_seeds: Set[str],
    prompt_edit: str,
    protected_sinks: Set[str],
    forced_unlocked_units: Set[str],
    forced_propagations: Set[str],
    refuted_cut_modes: Set[Tuple[str, str, str]],
    allow_adapters: bool,
) -> Tuple[
    List[Tuple[str, ...]],
    Dict[str, Tuple[RepairStrategy, ...]],
    Set[Tuple[str, RepairStrategy, str]],
    List[Tuple[str, RepairStrategy, str, RepairStrategy, str]],
    Optional[str],
]:
    """Construct coupled disjunctive seed clauses, allowed per-unit modes, call-site compatibilities, and diamond rules."""
    prompt_low = prompt_edit.lower()

    # Mandatory edit seeds are permission constraints, not localization candidates.
    # A lexical mention of a downstream unit cannot justify replacing a seed by
    # a disjunction; such alternatives require an explicit task-realization model.
    required = set(candidate_seeds) | set(forced_unlocked_units)
    conflict = required & protected_sinks
    if conflict:
        return [], {}, set(), [], f"Mandatory edit units {sorted(conflict)} conflict with explicit protection constraints"
    clauses: List[Tuple[str, ...]] = [(u,) for u in pdg.unit_order if u in required]

    forbids_adapter = bool(
        re.search(
            r"\b(remove|drop|delete|rename\s+projected|rename\s+column|rename\s+attribute|update\s+all\s+callers|update\s+downstream|no\s+default\s+value|must\s+require|required\s+second\s+positional|required\s+positional)\b",
            prompt_low,
        )
    )
    allows_default_adapter = allow_adapters and (not forbids_adapter) and pdg.domain == "python"

    # Allowed active modes when x_u == 1
    allowed_modes: Dict[str, Tuple[RepairStrategy, ...]] = {}
    for uid in pdg.unit_order:
        has_unknown_out = any(
            e.is_mandatory_on_activation and e.edge_type in (EdgeType.UNKNOWN_UNRESOLVED, EdgeType.SHARED_STATE)
            for e in pdg.outgoing_edges(uid)
        )
        if uid in forced_propagations or has_unknown_out:
            allowed_modes[uid] = (RepairStrategy.PROPAGATE_CALLERS,)
        elif uid in interface_mutating_seeds:
            if allows_default_adapter and pdg.units[uid].unit_kind == "function":
                allowed_modes[uid] = (RepairStrategy.PROPAGATE_CALLERS, RepairStrategy.COMPATIBLE_ADAPTER)
            else:
                allowed_modes[uid] = (RepairStrategy.PROPAGATE_CALLERS,)
        else:
            m_list = [RepairStrategy.PRESERVE_INTERFACE, RepairStrategy.PROPAGATE_CALLERS]
            if allows_default_adapter and pdg.units[uid].unit_kind == "function":
                m_list.append(RepairStrategy.COMPATIBLE_ADAPTER)
            allowed_modes[uid] = tuple(m_list)

    # Build incompatible `(u, mode, v)` triples where `Phi_{u, mode, v} == 0` (forces `mu_{u, mode} <= x_v`)
    incompatible_triples: Set[Tuple[str, RepairStrategy, str]] = set()
    for u_str, m_str, v_str in refuted_cut_modes:
        if u_str in pdg.units and v_str in pdg.units:
            for st in RepairStrategy:
                if st.value == m_str:
                    incompatible_triples.add((u_str, st, v_str))

    direct_pairs = {
        (e.source, e.target)
        for e in pdg.edges
        if e.source != e.target and e.edge_type != EdgeType.TRANSITIVE and e.is_mandatory_on_activation
    }
    for u, v in sorted(direct_pairs):
        etypes = {
            e.edge_type for e in pdg.edges
            if e.source == u and e.target == v and e.edge_type != EdgeType.TRANSITIVE and e.is_mandatory_on_activation
        }
        # 1. PROPAGATE_CALLERS (breaking signature/schema change) always requires unlocking consumer `v`
        incompatible_triples.add((u, RepairStrategy.PROPAGATE_CALLERS, v))

        # An unconditional/unknown obligation is not disabled by choosing an
        # interface-preserving mode. Shared-state obligations are conservative.
        has_unconditional = any(e.source == u and e.target == v and e.is_mandatory_on_activation
            and e.activation in (ActivationCondition.ALWAYS, ActivationCondition.CONSERVATIVE_UNKNOWN)
            for e in pdg.edges)
        if has_unconditional or EdgeType.UNKNOWN_UNRESOLVED in etypes or EdgeType.SHARED_STATE in etypes:
            for st in RepairStrategy:
                incompatible_triples.add((u, st, v))
            continue

        # Conservative SQL restriction in this finite model: no unverified
        # upstream edit may cross a protected sink. This may reject valid repairs;
        # it is not proof that every semantic edit of the producer changes rows.
        if pdg.domain == "sql" and v in protected_sinks:
            for st in RepairStrategy:
                incompatible_triples.add((u, st, v))
            continue

        # 4. Python static call-site check on `v -> u`: if `v` unpacks `*args`/`**kwargs` or aliases `u` as a
        # first-class function object, `COMPATIBLE_ADAPTER` cannot statically isolate `v`!
        if pdg.domain == "python" and pdg.units[u].unit_kind == "function":
            try:
                ref_mode, _ = extract_consumer_call_projections(pdg.units[v].source_text, u)
                if ref_mode == "DYNAMIC_OR_ALIASED":
                    incompatible_triples.add((u, RepairStrategy.COMPATIBLE_ADAPTER, v))
            except Exception:
                incompatible_triples.add((u, RepairStrategy.COMPATIBLE_ADAPTER, v))

    # Former adapter/propagate diamond rows added no feasible-set restriction:
    # mu_propagate <= x_consumer already implies mu_adapter + mu_propagate
    # - x_consumer <= 1. Keep the return shape, but do not report fake coupling.
    diamond_clauses: List[Tuple[str, RepairStrategy, str, RepairStrategy, str]] = []

    return clauses, allowed_modes, incompatible_triples, diamond_clauses, None


def solve_minimum_cost_region(
    pdg: ProgramDependenceGraph,
    mandatory_seeds: Set[str],
    interface_mutating_seeds: Set[str],
    prompt_edit: str,
    objective: CostObjective = CostObjective.SOURCE_TOKENS,
    forced_unlocked_units: Optional[Set[str]] = None,
    forced_propagations: Optional[Set[str]] = None,
    explicit_protected_sinks: Optional[Set[str]] = None,
    refuted_cut_modes: Optional[Set[Tuple[str, str, str]]] = None,
    allow_level_b_alternatives: bool = True,
) -> Tuple[Set[str], Dict[str, RepairStrategy], MinimalityCertificateEvidence]:
    """Solve the declared finite permission/mode model with hard protection.

    Unknown solver outcomes remain UNKNOWN_SOLVER. A feasible numeric solution
    does not establish semantic task completion or repair-mode realizability.
    """
    forced_unlocked_units = forced_unlocked_units or set()
    forced_propagations = forced_propagations or set()
    refuted_cut_modes = refuted_cut_modes or set()

    inferred_prot = extract_explicit_protected_sinks(prompt_edit, pdg)
    prot_sinks = (set(explicit_protected_sinks) if explicit_protected_sinks is not None else set()) | inferred_prot

    unit_costs = compute_unit_costs(pdg, objective)
    sigma_costs, rho_costs = compute_exact_header_and_edge_costs(pdg, objective)

    # Least closure relative to explicitly activated mandatory obligations.
    # Newly included units are processed even when their signatures do not change.
    raw_seeds = set(mandatory_seeds) | set(forced_unlocked_units)
    mentioned = raw_seeds | set(interface_mutating_seeds) | set(forced_propagations) | prot_sinks
    if mentioned - set(pdg.units):
        raise ValueError("Unknown unit identifiers: " + ", ".join(sorted(mentioned - set(pdg.units))))
    lfp_region = set(raw_seeds)
    lfp_witnesses = {u: [] for u in raw_seeds}
    lfp_q = deque(u for u in pdg.unit_order if u in raw_seeds)
    outgoing = {u: [] for u in pdg.unit_order}
    for edge in pdg.edges:
        if edge.source in outgoing:
            outgoing[edge.source].append(edge)
    while lfp_q:
        cur = lfp_q.popleft()
        mutating = cur in interface_mutating_seeds or cur in forced_propagations
        is_state = pdg.units[cur].unit_kind in ("module_state", "variable") or bool(pdg.units[cur].effects.writes_globals)
        for edge in outgoing[cur]:
            if edge.target in pdg.units and _edge_activates(edge, mutating, is_state) and edge.target not in lfp_region:
                lfp_region.add(edge.target)
                lfp_witnesses[edge.target] = lfp_witnesses[cur] + [(cur, edge.edge_type.value, edge.target)]
                lfp_q.append(edge.target)
    lfp_cost = sum(unit_costs[u] for u in lfp_region if u in unit_costs)

    if not allow_level_b_alternatives or not pdg.unit_order:
        if lfp_region & prot_sinks:
            hit = sorted(lfp_region & prot_sinks)
            ev_inf = MinimalityCertificateEvidence(
                level="LEVEL_A_LFP",
                certification_status="INFEASIBLE_PROTECTED_CONFLICT",
                solver_backend="knaster_tarski_lfp",
                objective_name=objective.value,
                achieved_cost=float("inf"),
                conservative_lfp_cost=lfp_cost,
                mandatory_seeds=tuple(sorted(raw_seeds)),
                disjunctive_seed_clauses=tuple((s,) for s in sorted(raw_seeds)),
                protected_sinks=tuple(sorted(prot_sinks)),
                refuted_cut_modes=tuple(sorted(refuted_cut_modes)),
                cut_boundary_edges=(),
                selected_units=(),
                chosen_strategies={},
                rejected_alternatives=(),
                witness_paths={},
                exhaustive_feasible_count=0,
                strict_lower_bound_cost=float("inf"),
                graph_digest=pdg.graph_digest(),
                infeasibility_reason=f"Level-A LFP closure reaches protected observation sink(s) {hit}",
            )
            return set(), {}, ev_inf

        chosen_a = {
            u: (
                RepairStrategy.PROPAGATE_CALLERS
                if (u in interface_mutating_seeds or u in forced_propagations)
                else RepairStrategy.PRESERVE_INTERFACE
            )
            for u in lfp_region
        }
        cut_a = tuple(
            sorted(
                (e.source, e.target, e.edge_type.value)
                for e in pdg.edges
                if e.source in lfp_region and e.target not in lfp_region and e.edge_type != EdgeType.TRANSITIVE
            )
        )
        wpaths = {u: lfp_witnesses[u] for u in sorted(lfp_region)}
        ev_a = MinimalityCertificateEvidence(
            level="LEVEL_A_LFP",
            certification_status="CERTIFIED_OPTIMAL",
            solver_backend="knaster_tarski_lfp",
            objective_name=objective.value,
            achieved_cost=lfp_cost,
            conservative_lfp_cost=lfp_cost,
            mandatory_seeds=tuple(sorted(raw_seeds)),
            disjunctive_seed_clauses=tuple((s,) for s in sorted(raw_seeds)),
            protected_sinks=tuple(sorted(prot_sinks)),
            refuted_cut_modes=tuple(sorted(refuted_cut_modes)),
            cut_boundary_edges=cut_a,
            selected_units=tuple(u for u in pdg.unit_order if u in lfp_region),
            chosen_strategies={k: v.value for k, v in chosen_a.items()},
            rejected_alternatives=(),
            witness_paths=wpaths,
            exhaustive_feasible_count=1,
            strict_lower_bound_cost=lfp_cost,
            graph_digest=pdg.graph_digest(),
        )
        return lfp_region, chosen_a, ev_a

    # Build Coupled Multi-Mode & Disjunctive Semantic Repair MILP
    clauses, allowed_modes, incomp_triples, diamond_clauses, pre_conflict = (
        _build_disjunctive_seed_clauses_and_compatibility(
            pdg=pdg,
            candidate_seeds=raw_seeds,
            interface_mutating_seeds=interface_mutating_seeds,
            prompt_edit=prompt_edit,
            protected_sinks=prot_sinks,
            forced_unlocked_units=forced_unlocked_units,
            forced_propagations=forced_propagations,
            refuted_cut_modes=refuted_cut_modes,
            allow_adapters=True,
        )
    )
    if pre_conflict is not None:
        ev_pre = MinimalityCertificateEvidence(
            level="LEVEL_B_COUPLED_SEMANTIC_CUT",
            certification_status="INFEASIBLE_PROTECTED_CONFLICT",
            solver_backend="coupled_multimode_milp",
            objective_name=objective.value,
            achieved_cost=float("inf"),
            conservative_lfp_cost=lfp_cost,
            mandatory_seeds=tuple(sorted(raw_seeds)),
            disjunctive_seed_clauses=tuple(clauses),
            protected_sinks=tuple(sorted(prot_sinks)),
            refuted_cut_modes=tuple(sorted(refuted_cut_modes)),
            cut_boundary_edges=(),
            selected_units=(),
            chosen_strategies={},
            rejected_alternatives=(),
            witness_paths={},
            exhaustive_feasible_count=0,
            strict_lower_bound_cost=float("inf"),
            graph_digest=pdg.graph_digest(),
            infeasibility_reason=pre_conflict,
        )
        return set(), {}, ev_pre

    n_u = len(pdg.unit_order)
    u_idx = {u: i for i, u in enumerate(pdg.unit_order)}
    active_strats = [
        RepairStrategy.PRESERVE_INTERFACE,
        RepairStrategy.COMPATIBLE_ADAPTER,
        RepairStrategy.PROPAGATE_CALLERS,
    ]

    # Variable layout:
    #   0 .. n_u - 1                 : x_u in {0, 1}
    #   n_u .. n_u + 3*n_u - 1       : mu_{u, m} in {0, 1} for m in active_strats
    #   n_u + 3*n_u .. total_vars-1  : z_{u, v} in {0, 1} for directed edges (u, v)
    mu_idx: Dict[Tuple[str, RepairStrategy], int] = {}
    cursor = n_u
    for u in pdg.unit_order:
        for st in active_strats:
            mu_idx[(u, st)] = cursor
            cursor += 1

    edge_list = sorted(rho_costs.keys())
    z_idx: Dict[Tuple[str, str], int] = {}
    for e_pair in edge_list:
        z_idx[e_pair] = cursor
        cursor += 1

    total_vars = cursor
    c_vec = np.zeros(total_vars, dtype=float)
    lb = np.zeros(total_vars, dtype=float)
    ub = np.ones(total_vars, dtype=float)

    for u in pdg.unit_order:
        c_vec[u_idx[u]] = unit_costs[u]
        c_vec[mu_idx[(u, RepairStrategy.COMPATIBLE_ADAPTER)]] = sigma_costs[u]
        # Hard unrelaxable protection constraint: x_p == 0 for p in O_protect!
        if u in prot_sinks:
            ub[u_idx[u]] = 0.0
            for st in active_strats:
                ub[mu_idx[(u, st)]] = 0.0
        else:
            for st in active_strats:
                if st not in allowed_modes[u]:
                    ub[mu_idx[(u, st)]] = 0.0

    for e_pair in edge_list:
        c_vec[z_idx[e_pair]] = rho_costs[e_pair]

    rows: List[np.ndarray] = []
    rhs_lb: List[float] = []
    rhs_ub: List[float] = []

    # (1) Mode partition: sum_{m in active_strats} mu_{u, m} - x_u == 0
    for u in pdg.unit_order:
        row = np.zeros(total_vars, dtype=float)
        row[u_idx[u]] = -1.0
        for st in active_strats:
            row[mu_idx[(u, st)]] = 1.0
        rows.append(row)
        rhs_lb.append(0.0)
        rhs_ub.append(0.0)

    # (2) Mandatory permission clauses; each supplied seed remains required.
    for clause in clauses:
        row = np.zeros(total_vars, dtype=float)
        for w in clause:
            row[u_idx[w]] = 1.0
        rows.append(row)
        rhs_lb.append(1.0)
        rhs_ub.append(np.inf)

    # (3) Cut-edge activation: z_{u,v} - x_u + x_v >= 0
    for u, v in edge_list:
        row = np.zeros(total_vars, dtype=float)
        row[z_idx[(u, v)]] = 1.0
        row[u_idx[u]] = -1.0
        row[u_idx[v]] = 1.0
        rows.append(row)
        rhs_lb.append(0.0)
        rhs_ub.append(np.inf)

    # (4) Candidate-dependent mode-call compatibility: mu_{u, m} - x_v <= 0 whenever Phi_{u, m, v} == 0
    for u, st, v in sorted(incomp_triples, key=lambda t: (t[0], t[1].value, t[2])):
        row = np.zeros(total_vars, dtype=float)
        row[mu_idx[(u, st)]] = 1.0
        row[u_idx[v]] = -1.0
        rows.append(row)
        rhs_lb.append(-np.inf)
        rhs_ub.append(0.0)

    # (5) Multi-producer diamond join consistency: mu_{u1, m1} + mu_{u2, m2} - x_v <= 1
    for u1, st1, u2, st2, v in diamond_clauses:
        row = np.zeros(total_vars, dtype=float)
        row[mu_idx[(u1, st1)]] = 1.0
        row[mu_idx[(u2, st2)]] = 1.0
        row[u_idx[v]] = -1.0
        rows.append(row)
        rhs_lb.append(-np.inf)
        rhs_ub.append(1.0)

    constraints = [LinearConstraint(np.vstack(rows), rhs_lb, rhs_ub)] if rows else []
    res = milp(
        c=c_vec,
        integrality=np.ones(total_vars, dtype=int),
        bounds=Bounds(lb, ub),
        constraints=constraints,
    )

    validation_error = ""
    if res.success and res.x is not None:
        try:
            raw = np.asarray(res.x, dtype=float)
            rounded = np.round(raw)
            if raw.shape != c_vec.shape or not np.all(np.isfinite(raw)):
                validation_error = "Malformed/nonfinite solver assignment"
            elif np.max(np.abs(raw - rounded), initial=0.0) > 1e-6 or np.any(rounded < lb) or np.any(rounded > ub):
                validation_error = "Solver assignment violates integrality or variable bounds"
            elif rows and (np.any(np.vstack(rows) @ rounded < np.asarray(rhs_lb) - 1e-6)
                           or np.any(np.vstack(rows) @ rounded > np.asarray(rhs_ub) + 1e-6)):
                validation_error = "Solver assignment violates declared linear constraints"
        except (TypeError, ValueError):
            validation_error = "Malformed solver assignment"
    if not res.success or res.x is None or validation_error:
        # Status 2 is HiGHS' infeasible report. A timeout/error is not a proof of
        # protected conflict, and an unverified incumbent is not accepted here.
        solver_code = getattr(res, "status", None)
        reported_infeasible = solver_code == 2 and not validation_error
        ev_inf = MinimalityCertificateEvidence(
            level="LEVEL_B_COUPLED_SEMANTIC_CUT",
            certification_status="INFEASIBLE_PROTECTED_CONFLICT" if reported_infeasible else "UNKNOWN_SOLVER",
            solver_backend="coupled_multimode_milp",
            objective_name=objective.value,
            achieved_cost=float("inf"),
            conservative_lfp_cost=lfp_cost,
            mandatory_seeds=tuple(sorted(raw_seeds)),
            disjunctive_seed_clauses=tuple(clauses),
            protected_sinks=tuple(sorted(prot_sinks)),
            refuted_cut_modes=tuple(sorted(refuted_cut_modes)),
            cut_boundary_edges=(),
            selected_units=(),
            chosen_strategies={},
            rejected_alternatives=(),
            witness_paths={},
            exhaustive_feasible_count=None,
            strict_lower_bound_cost=float("inf"),
            graph_digest=pdg.graph_digest(),
            infeasibility_reason=("Solver reported model infeasible" if reported_infeasible else "Solver did not establish a feasible result")
                + f" (status={solver_code}): {validation_error or getattr(res, 'message', '')}",
            solver_status=solver_code,
            solver_message=str(getattr(res, "message", "")),
        )
        return set(), {}, ev_inf

    sol = np.round(res.x).astype(int)
    selected_set = {u for u in pdg.unit_order if sol[u_idx[u]] == 1}
    assert not (selected_set & prot_sinks), "Protected sink invariance violated!"

    chosen_strats: Dict[str, RepairStrategy] = {}
    for u in pdg.unit_order:
        if u in selected_set:
            for st in active_strats:
                if sol[mu_idx[(u, st)]] == 1:
                    chosen_strats[u] = st
                    break

    achieved_cost = float(np.dot(c_vec, sol))
    reported_bound = getattr(res, "mip_dual_bound", None)
    lower_bound = float(reported_bound) if reported_bound is not None and np.isfinite(reported_bound) else 0.0
    solver_backend = "coupled_multimode_highs_milp"
    cert_status = "FEASIBLE"  # HiGHS primal/dual agreement is not an independent proof.

    # Exhaustive finite-model cross-check (shares model construction; semantic
    # evidence and independent implementation validation remain separate).
    exhaustive_cnt: Optional[int] = None
    rejected_alts: List[Dict[str, object]] = []
    free_units = [u for u in pdg.unit_order if u not in prot_sinks]
    if len(free_units) <= 12:
        feasible_enum = _exhaustive_enumerate_coupled_repairs(
            pdg=pdg,
            free_units=free_units,
            clauses=clauses,
            allowed_modes=allowed_modes,
            incomp_triples=incomp_triples,
            diamond_clauses=diamond_clauses,
            unit_costs=unit_costs,
            sigma_costs=sigma_costs,
            rho_costs=rho_costs,
        )
        exhaustive_cnt = len(feasible_enum)
        if feasible_enum:
            min_enum_c, enum_region, enum_modes = feasible_enum[0]
            assert abs(min_enum_c - achieved_cost) <= 1e-4, (
                f"Coupled MILP ({achieved_cost}) diverged from exhaustive optimum ({min_enum_c})"
            )
            # Choose deterministically among enumerated optimum assignments.
            selected_set = set(enum_region)
            chosen_strats = {u: RepairStrategy(st) for u, st in enum_modes.items()}
            achieved_cost = min_enum_c
            lower_bound = min_enum_c
            solver_backend = "coupled_multimode_highs_milp+exhaustive_verified"
            cert_status = "CERTIFIED_OPTIMAL"
            for alt_c, alt_R, alt_st in feasible_enum[1:4]:
                rejected_alts.append(
                    {
                        "units": list(alt_R),
                        "strategies": alt_st,
                        "cost": round(alt_c, 6),
                        "cost_delta": round(alt_c - achieved_cost, 6),
                    }
                )

    cut_edges_active: List[Tuple[str, str, str]] = []
    for u, v in edge_list:
        if u in selected_set and v not in selected_set:
            etypes = sorted(
                e.edge_type.value
                for e in pdg.edges
                if e.source == u and e.target == v and e.edge_type != EdgeType.TRANSITIVE
            )
            cut_edges_active.append((u, v, etypes[0] if etypes else "call"))

    ordered_selected = tuple(u for u in pdg.unit_order if u in selected_set)
    effective_roots = {w for cl in clauses for w in cl if w in selected_set}
    witness_paths: Dict[str, List[Tuple[str, str, str]]] = {}
    for u in ordered_selected:
        if u in effective_roots:
            witness_paths[u] = []
        else:
            best_p: List[Tuple[str, str, str]] = []
            for s in sorted(effective_roots):
                p = pdg.shortest_witness_path(s, u)
                if p and (not best_p or len(p) < len(best_p)):
                    best_p = p
            witness_paths[u] = best_p

    evidence = MinimalityCertificateEvidence(
        level="LEVEL_B_COUPLED_SEMANTIC_CUT",
        certification_status=cert_status,
        solver_backend=solver_backend,
        objective_name=objective.value,
        achieved_cost=achieved_cost,
        conservative_lfp_cost=lfp_cost,
        mandatory_seeds=tuple(sorted(raw_seeds)),
        disjunctive_seed_clauses=tuple(clauses),
        protected_sinks=tuple(sorted(prot_sinks)),
        refuted_cut_modes=tuple(sorted(refuted_cut_modes)),
        cut_boundary_edges=tuple(cut_edges_active),
        selected_units=ordered_selected,
        chosen_strategies={k: v.value for k, v in chosen_strats.items()},
        rejected_alternatives=tuple(rejected_alts),
        witness_paths=witness_paths,
        exhaustive_feasible_count=exhaustive_cnt,
        strict_lower_bound_cost=lower_bound,
        graph_digest=pdg.graph_digest(),
        solver_status=getattr(res, "status", None),
        solver_message=str(getattr(res, "message", "")),
    )
    return selected_set, chosen_strats, evidence


def _exhaustive_enumerate_coupled_repairs(
    pdg: ProgramDependenceGraph,
    free_units: Sequence[str],
    clauses: Sequence[Tuple[str, ...]],
    allowed_modes: Dict[str, Tuple[RepairStrategy, ...]],
    incomp_triples: Set[Tuple[str, RepairStrategy, str]],
    diamond_clauses: Sequence[Tuple[str, RepairStrategy, str, RepairStrategy, str]],
    unit_costs: Dict[str, float],
    sigma_costs: Dict[str, float],
    rho_costs: Dict[Tuple[str, str], float],
) -> List[Tuple[float, Tuple[str, ...], Dict[str, str]]]:
    """Enumerate the supplied finite numerical constraints, not program semantics."""
    results: List[Tuple[float, Tuple[str, ...], Dict[str, str]]] = []
    diamond_by_v: Dict[str, List[Tuple[str, RepairStrategy, str, RepairStrategy]]] = {}
    for u1, st1, u2, st2, v in diamond_clauses:
        diamond_by_v.setdefault(v, []).append((u1, st1, u2, st2))

    for r_sz in range(0, len(free_units) + 1):
        for subset in itertools.combinations(free_units, r_sz):
            cand_R = set(subset)
            if not all(any(w in cand_R for w in cl) for cl in clauses):
                continue

            # Filter admissible modes for each `u in cand_R` given `cand_R`
            per_unit_admissible: List[List[RepairStrategy]] = []
            ordered_R = [u for u in pdg.unit_order if u in cand_R]
            possible = True
            for u in ordered_R:
                valid_m = [
                    st for st in allowed_modes[u]
                    if all((v in cand_R) for (uu, ss, v) in incomp_triples if uu == u and ss == st)
                ]
                if not valid_m:
                    possible = False
                    break
                per_unit_admissible.append(valid_m)
            if not possible:
                continue

            # Check joint mode combinations (handles multi-producer diamond constraints!)
            base_v_cost = sum(unit_costs[u] for u in cand_R)
            cut_e_cost = sum(
                c_e for (u, v), c_e in rho_costs.items()
                if u in cand_R and v not in cand_R
            )

            best_combo_cost: Optional[float] = None
            best_combo_map: Dict[str, str] = {}
            for combo in itertools.product(*per_unit_admissible):
                m_map = dict(zip(ordered_R, combo))
                # Verify diamond join consistency on frozen consumers `v not in cand_R`
                diamond_ok = True
                for v, d_rules in diamond_by_v.items():
                    if v in cand_R:
                        continue
                    for u1, st1, u2, st2 in d_rules:
                        if m_map.get(u1) == st1 and m_map.get(u2) == st2:
                            diamond_ok = False
                            break
                    if not diamond_ok:
                        break
                if not diamond_ok:
                    continue

                sig_cost = sum(
                    sigma_costs[u] for u, st in m_map.items()
                    if st == RepairStrategy.COMPATIBLE_ADAPTER
                )
                tot_c = base_v_cost + cut_e_cost + sig_cost
                if best_combo_cost is None or (tot_c, tuple(st.value for st in combo)) < (best_combo_cost, tuple(best_combo_map.get(u, "") for u in ordered_R)):
                    best_combo_cost = tot_c
                    best_combo_map = {u: st.value for u, st in m_map.items()}

            if best_combo_cost is not None:
                results.append((best_combo_cost, tuple(ordered_R), best_combo_map))

    results.sort(key=lambda item: (item[0], item[1], tuple(sorted(item[2].items()))))
    return results
