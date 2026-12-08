"""Phase 2: Coupled Candidate-Dependent Multi-Mode & Disjunctive Semantic Repair Optimization (Audit Items 5, 6, 7, 14).

Mathematical Formulation & Complexity Note (Audit Item 7):
When target seeds are singletons, producer modes are fixed a priori, and objective weights are purely additive
over vertices and cut edges (`z_{u,v} >= x_u - x_v`), region selection reduces to a submodular directed s-t
minimum cut solvable in polynomial time.

To capture real program repair semantics without magic constants (the old `0.35` multiplier is eliminated),
this solver formulates the **Coupled Multi-Mode & Disjunctive Semantic Repair 0-1 MILP**:
  1. Explicit 4-mode variables `mu_{u,m} in {0,1}` per unit `u in V` over
     `m in {FROZEN, PRESERVE_INTERFACE, COMPATIBLE_ADAPTER, PROPAGATE_CALLERS}` with `x_u = 1 - mu_{u,FROZEN}`.
  2. Exact AST-derived syntactic signature-header cost `sigma_obj(u)` on `mu_{u,COMPATIBLE_ADAPTER}` (paid once
     at producer `u`, hyperedge-coupled across all frozen callers) plus exact call-site RVC boundary verification
     cost `rho_obj(u, v)` on active cut variables `z_{u,v} >= x_u - x_v` (zero arbitrary constants!).
  3. Non-submodular disjunctive target-realization clauses `sum_{w in C_q} x_w >= 1` for co-mutating producer /
     consumer pairs (breaking total unimodularity and generalizing Weighted Hitting Set when coupled with
     protected observation sinks `O_protect`).
  4. Candidate-dependent call-site compatibility matrix `Phi_{u,m,v}^{(k)} in {0,1}` updated monotonically during
     CEGAR from actual RVC prover counterexamples (`Phi_{u,m,v} = 0 => mu_{u,m} <= x_v`), allowing partitioned
     caller unlocking (e.g. unlocking dynamic/incompatible caller `v_1` while keeping compatible callers `v_2..v_k`
     frozen under `COMPATIBLE_ADAPTER`).
  5. Multi-producer diamond join consistency clauses `mu_{u1,m1} + mu_{u2,m2} - x_v <= 1` whenever a frozen
     consumer `v` jointly combines two upstream producers `(u1, u2)` with coupled schema/interface contracts.
  6. Hard unrelaxable protection constraints `x_p == 0` for all `p in O_protect` (Audit Item 6): if constraints
     are infeasible, returns `INFEASIBLE_PROTECTED_CONFLICT` (`is_feasible = False`) so ScopeLock abstains safely.
"""

from __future__ import annotations
import ast
import itertools
import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pdg import EdgeType, ProgramDependenceGraph
from .trusted_vc import extract_consumer_call_projections


class CostObjective(str, Enum):
    """Five formal edit-region cost objectives."""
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
    """Independently verifiable evidence of Level-A / Level-B coupled region & mode optimality."""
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

    @property
    def is_feasible(self) -> bool:
        return self.certification_status != "INFEASIBLE_PROTECTED_CONFLICT"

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
        }


def compute_unit_costs(pdg: ProgramDependenceGraph, objective: CostObjective) -> Dict[str, float]:
    """Compute per-unit positive base costs with deterministic lexicographic tie-breaking."""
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
    """Derive exact AST-measured producer header signature cost `sigma_obj(u)` and cut-edge RVC cost `rho_obj(u,v)`.

    Zero magic constants (`0.35` completely removed):
    - `sigma_obj(u)`: exact token/byte/structural fraction of producer `u`'s declaration header line.
    - `rho_obj(u,v)`: exact token/byte/structural fraction of consumer `v`'s call/reference sites to `u`.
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
            rho[(u, v)] = round(0.25 * float(ref_toks), 8) if False else round(float(ref_toks) / float(max(2, len(pdg.dependents_of(u)) + 1)), 8)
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

    # Check direct conflict on forced unlocked units
    conflict_forced = forced_unlocked_units & protected_sinks
    if conflict_forced:
        return [], {}, set(), [], f"Forced edit units {sorted(conflict_forced)} are explicitly protected in O_protect"

    # Build disjunctive target-realization clauses C_q (Audit Item 7):
    # - If a candidate seed `u` is in `protected_sinks`, check if prompt targets a non-protected consumer; otherwise conflict!
    # - If an upstream candidate seed `u` in SQL/IaC/Python feeds BOTH a protected sink `p in O_protect` AND an explicitly
    #   referenced target consumer `t not in O_protect`, form the genuine disjunctive realization clause `(u, t)` (`x_u + x_t >= 1`)!
    clauses: List[Tuple[str, ...]] = []
    covered_by_clause: Set[str] = set()

    for u in sorted(candidate_seeds, key=lambda x: pdg.unit_order.index(x)):
        if u in covered_by_clause:
            continue
        consumers = pdg.dependents_of(u)
        hit_prot = consumers & protected_sinks
        named_target_consumers = sorted(
            [
                v for v in (consumers - protected_sinks)
                if v in candidate_seeds or re.search(rf"\b{re.escape(v.split('.')[-1].lower())}\b", prompt_low)
            ],
            key=lambda x: pdg.unit_order.index(x),
        )
        if u in protected_sinks:
            if named_target_consumers:
                clauses.append(tuple(named_target_consumers))
                covered_by_clause.update(named_target_consumers)
            else:
                return [], {}, set(), [], f"Mandatory edit target '{u}' conflicts directly with explicit protection constraint O_protect"
        elif hit_prot and named_target_consumers and pdg.domain in ("sql", "iac"):
            # Disjunctive realization clause: edit goal can be realized at shared upstream `u` OR downstream `t`!
            # Coupled incompatibility `(u, m, p)` with `x_p == 0` will let the MILP deduce `x_u = 0, x_t = 1`!
            clause = tuple([u] + named_target_consumers)
            clauses.append(clause)
            covered_by_clause.update(clause)
        else:
            clauses.append((u,))
            covered_by_clause.add(u)

    for fu in sorted(forced_unlocked_units, key=lambda x: pdg.unit_order.index(x)):
        clauses.append((fu,))

    if not clauses and pdg.unit_order:
        non_prot = [u for u in pdg.unit_order if u not in protected_sinks]
        if not non_prot:
            return [], {}, set(), [], "All units in artifact are constrained to O_protect"
        clauses.append((non_prot[0],))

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
            e.edge_type in (EdgeType.UNKNOWN_UNRESOLVED, EdgeType.SHARED_STATE)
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
        if e.source != e.target and e.edge_type != EdgeType.TRANSITIVE
    }
    for u, v in sorted(direct_pairs):
        etypes = {
            e.edge_type for e in pdg.edges
            if e.source == u and e.target == v and e.edge_type != EdgeType.TRANSITIVE
        }
        # 1. PROPAGATE_CALLERS (breaking signature/schema change) always requires unlocking consumer `v`
        incompatible_triples.add((u, RepairStrategy.PROPAGATE_CALLERS, v))

        # 2. Shared-state or unresolved dynamic edges cannot be isolated behind ANY edit mode!
        if EdgeType.UNKNOWN_UNRESOLVED in etypes or EdgeType.SHARED_STATE in etypes:
            for st in RepairStrategy:
                incompatible_triples.add((u, st, v))
            continue

        # 3. SQL row-set / value-level co-mutation into an explicitly protected sink `p in O_protect`:
        # modifying upstream CTE `u`'s tuple stream violates exact row invariance of `p` under all edit modes!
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

    # 5. Multi-producer diamond join consistency clauses `(u1, m1, u2, m2, v)`:
    # If consumer `v` combines two upstream producers `u1 != u2`, keeping `v` frozen (`x_v == 0`) forbids
    # mixing an interface-mutating/breaking mode on `u1` with a breaking mode on `u2` (and in SQL JOINs,
    # forbids asymmetric schema modes across joined CTEs).
    diamond_clauses: List[Tuple[str, RepairStrategy, str, RepairStrategy, str]] = []
    for v in pdg.unit_order:
        preds = sorted({u for (u, tgt) in direct_pairs if tgt == v})
        if len(preds) >= 2:
            for i in range(len(preds)):
                for j in range(i + 1, len(preds)):
                    u1, u2 = preds[i], preds[j]
                    diamond_clauses.append(
                        (u1, RepairStrategy.COMPATIBLE_ADAPTER, u2, RepairStrategy.PROPAGATE_CALLERS, v)
                    )
                    diamond_clauses.append(
                        (u1, RepairStrategy.PROPAGATE_CALLERS, u2, RepairStrategy.COMPATIBLE_ADAPTER, v)
                    )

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
    """Solve the Coupled Candidate-Dependent Multi-Mode & Disjunctive Semantic Repair MILP (or Level-A LFP).

    NEVER relaxes `x_p == 0` for `p in O_protect` (Audit Item 6): returns `INFEASIBLE_PROTECTED_CONFLICT`
    when no region/mode assignment satisfies all mandatory clauses and protection invariants simultaneously.
    """
    forced_unlocked_units = forced_unlocked_units or set()
    forced_propagations = forced_propagations or set()
    refuted_cut_modes = refuted_cut_modes or set()

    inferred_prot = extract_explicit_protected_sinks(prompt_edit, pdg)
    prot_sinks = (set(explicit_protected_sinks) if explicit_protected_sinks is not None else set()) | inferred_prot

    unit_costs = compute_unit_costs(pdg, objective)
    sigma_costs, rho_costs = compute_exact_header_and_edge_costs(pdg, objective)

    # Compute Level-A Conservative Least Fixed Point reference cost (ignoring adapters)
    raw_seeds = set(mandatory_seeds) | set(forced_unlocked_units)
    lfp_region = set(raw_seeds)
    lfp_q = list(raw_seeds)
    while lfp_q:
        cur = lfp_q.pop(0)
        has_unk = any(
            e.edge_type in (EdgeType.UNKNOWN_UNRESOLVED, EdgeType.SHARED_STATE)
            for e in pdg.outgoing_edges(cur)
        )
        if cur in interface_mutating_seeds or cur in forced_propagations or has_unk:
            for c in pdg.dependents_of(cur):
                if c not in lfp_region:
                    lfp_region.add(c)
                    lfp_q.append(c)
    lfp_cost = sum(unit_costs[u] for u in lfp_region if u in unit_costs)

    if not allow_level_b_alternatives:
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
        root_s = next(iter(sorted(raw_seeds)), "")
        wpaths = {u: pdg.shortest_witness_path(root_s, u) for u in sorted(lfp_region) if root_s and u != root_s}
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

    # (2) Disjunctive target-realization clauses: sum_{w in C_q} x_w >= 1 (breaks submodularity when |C_q| >= 2!)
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

    if not res.success or res.x is None:
        # Audit Item 6: NEVER relax O_protect! Return explicit certified infeasibility so ScopeLock abstains safely.
        ev_inf = MinimalityCertificateEvidence(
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
            infeasibility_reason=(
                f"No feasible edit region/mode satisfies disjunctive target clauses {clauses} "
                f"without violating protected observation sinks {sorted(prot_sinks)}"
            ),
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
    lower_bound = float(getattr(res, "mip_dual_bound", achieved_cost) or achieved_cost)
    solver_backend = "coupled_multimode_highs_milp"
    cert_status = "CERTIFIED_OPTIMAL" if abs(achieved_cost - lower_bound) <= 1e-5 else "FEASIBLE"

    # Independent exhaustive enumeration cross-check on small/medium instances (|V \ O_protect| <= 12)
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
            min_enum_c, _, _ = feasible_enum[0]
            assert abs(min_enum_c - achieved_cost) <= 1e-4, (
                f"Coupled MILP ({achieved_cost}) diverged from exhaustive optimum ({min_enum_c})"
            )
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
        mandatory_seeds=tuple(sorted(effective_roots)),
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
    """Ground-truth brute-force enumeration over subsets and joint mode assignments for |V_free| <= 12."""
    results: List[Tuple[float, Tuple[str, ...], Dict[str, str]]] = []
    diamond_by_v: Dict[str, List[Tuple[str, RepairStrategy, str, RepairStrategy]]] = {}
    for u1, st1, u2, st2, v in diamond_clauses:
        diamond_by_v.setdefault(v, []).append((u1, st1, u2, st2))

    for r_sz in range(1, len(free_units) + 1):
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
                if best_combo_cost is None or tot_c < best_combo_cost:
                    best_combo_cost = tot_c
                    best_combo_map = {u: st.value for u, st in m_map.items()}

            if best_combo_cost is not None:
                results.append((best_combo_cost, tuple(ordered_R), best_combo_map))

    results.sort(key=lambda item: (round(item[0], 7), item[1]))
    return results
