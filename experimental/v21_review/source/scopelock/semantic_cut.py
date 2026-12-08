"""Coupled Semantic Cut Interface & Exhaustive Small-Instance Comparison vs Static Additive Min-Cut (Audit Items 5, 6, 7, 14).

Provides:
  1. `solve_relational_semantic_cut`: Thin wrapper over the unified `solve_minimum_cost_region` Coupled
     Multi-Mode & Disjunctive Semantic Repair MILP (guaranteeing zero divergence between semantic-cut
     analysis, live CEGAR region selection, and certificate verification, and NEVER relaxing `O_protect`).
  2. `solve_static_additive_mincut_baseline`: The pure polynomial-time submodular directed s-t minimum-cut
     relaxation (`min sum c_u x_u + sum rho_e z_e` s.t. `z_{u,v} >= x_u - x_v`), retained explicitly so
     Audit Item 14 can compare Conservative LFP Closure vs. Static Additive s-t Min-Cut vs. Coupled
     Candidate-Dependent Multi-Mode Semantic Repair MILP across exhaustive small-instance graphs!
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .pdg import EdgeType, ProgramDependenceGraph, extract_pdg
from .region_optimizer import (
    CostObjective,
    RepairStrategy,
    compute_exact_header_and_edge_costs,
    compute_unit_costs,
    extract_explicit_protected_sinks,
    solve_minimum_cost_region,
)


@dataclass(frozen=True)
class SemanticCutSolution:
    """Exact solution (or certified infeasibility) of the Coupled Relational Semantic Repair problem."""
    editable_region: Set[str]
    frozen_region: Set[str]
    protected_sinks: Set[str]
    chosen_strategies: Dict[str, RepairStrategy]
    cut_boundary_edges: Tuple[Tuple[str, str, str], ...]
    co_mutation_redirected_from: Tuple[str, ...]
    objective_name: str
    total_cut_cost: float
    vertex_edit_cost: float
    boundary_rvc_cost: float
    status: str  # 'CERTIFIED_OPTIMAL_CUT' | 'FEASIBLE_CUT' | 'INFEASIBLE_PROTECTED_CONFLICT'
    infeasibility_reason: str = ""

    @property
    def is_feasible(self) -> bool:
        return self.status != "INFEASIBLE_PROTECTED_CONFLICT"

    def to_dict(self) -> Dict[str, object]:
        return {
            "editable_region": sorted(self.editable_region),
            "frozen_region": sorted(self.frozen_region),
            "protected_sinks": sorted(self.protected_sinks),
            "chosen_strategies": {k: v.value for k, v in self.chosen_strategies.items()},
            "cut_boundary_edges": [list(e) for e in self.cut_boundary_edges],
            "co_mutation_redirected_from": list(self.co_mutation_redirected_from),
            "objective_name": self.objective_name,
            "total_cut_cost": round(self.total_cut_cost, 6) if np.isfinite(self.total_cut_cost) else -1.0,
            "vertex_edit_cost": round(self.vertex_edit_cost, 6),
            "boundary_rvc_cost": round(self.boundary_rvc_cost, 6),
            "status": self.status,
            "infeasibility_reason": self.infeasibility_reason,
        }


def solve_relational_semantic_cut(
    pdg: ProgramDependenceGraph,
    candidate_seeds: Set[str],
    prompt_edit: str,
    interface_mutating_seeds: Optional[Set[str]] = None,
    objective: CostObjective = CostObjective.SOURCE_TOKENS,
    explicit_protected: Optional[Set[str]] = None,
    forbid_cut_edges: Optional[Set[Tuple[str, str]]] = None,
    refuted_cut_modes: Optional[Set[Tuple[str, str, str]]] = None,
) -> SemanticCutSolution:
    """Solve the unified Coupled Multi-Mode & Disjunctive Semantic Repair MILP without ever relaxing O_protect."""
    forbid_cut_edges = forbid_cut_edges or set()
    merged_refuted = set(refuted_cut_modes or set())
    for u, v in forbid_cut_edges:
        for st in RepairStrategy:
            merged_refuted.add((u, st.value, v))

    selected_R, chosen_strats, ev = solve_minimum_cost_region(
        pdg=pdg,
        mandatory_seeds=candidate_seeds,
        interface_mutating_seeds=interface_mutating_seeds or set(),
        prompt_edit=prompt_edit,
        objective=objective,
        explicit_protected_sinks=explicit_protected,
        refuted_cut_modes=merged_refuted,
        allow_level_b_alternatives=True,
    )

    if not ev.is_feasible:
        return SemanticCutSolution(
            editable_region=set(),
            frozen_region=set(pdg.unit_order),
            protected_sinks=set(ev.protected_sinks),
            chosen_strategies={},
            cut_boundary_edges=(),
            co_mutation_redirected_from=(),
            objective_name=objective.value,
            total_cut_cost=float("inf"),
            vertex_edit_cost=0.0,
            boundary_rvc_cost=0.0,
            status="INFEASIBLE_PROTECTED_CONFLICT",
            infeasibility_reason=ev.infeasibility_reason,
        )

    unit_costs = compute_unit_costs(pdg, objective)
    v_cost = sum(unit_costs[u] for u in selected_R)
    b_cost = max(0.0, ev.achieved_cost - v_cost)
    redirected = tuple(sorted(set(candidate_seeds) - selected_R))

    return SemanticCutSolution(
        editable_region=selected_R,
        frozen_region=set(pdg.unit_order) - selected_R,
        protected_sinks=set(ev.protected_sinks),
        chosen_strategies=chosen_strats,
        cut_boundary_edges=ev.cut_boundary_edges,
        co_mutation_redirected_from=redirected,
        objective_name=objective.value,
        total_cut_cost=ev.achieved_cost,
        vertex_edit_cost=v_cost,
        boundary_rvc_cost=b_cost,
        status="CERTIFIED_OPTIMAL_CUT" if ev.certification_status == "CERTIFIED_OPTIMAL" else "FEASIBLE_CUT",
    )


def solve_static_additive_mincut_baseline(
    pdg: ProgramDependenceGraph,
    mandatory_seeds: Set[str],
    protected_sinks: Set[str],
    objective: CostObjective = CostObjective.SOURCE_TOKENS,
) -> Tuple[Optional[Set[str]], float]:
    """Pure polynomial-time submodular directed s-t min-cut baseline (for Audit Item 7 & Item 14 comparison).

    Minimizes `sum_{u in V} c_u x_u + sum_{e=(u,v)} rho_e z_e` subject ONLY to `x_s = 1`, `x_p = 0`,
    hard non-isolatable edges `x_u <= x_v`, and `z_{u,v} >= x_u - x_v` (lacking producer mode hyperedges,
    disjunctive co-mutation clauses, per-call-site mode compatibility, and diamond join constraints).
    """
    if mandatory_seeds & protected_sinks:
        return None, float("inf")

    unit_costs = compute_unit_costs(pdg, objective)
    _, rho_costs = compute_exact_header_and_edge_costs(pdg, objective)

    n_u = len(pdg.unit_order)
    u_idx = {u: i for i, u in enumerate(pdg.unit_order)}
    edges = sorted(rho_costs.keys())
    tot = n_u + len(edges)

    c_vec = np.zeros(tot, dtype=float)
    lb = np.zeros(tot, dtype=float)
    ub = np.ones(tot, dtype=float)

    for u in pdg.unit_order:
        c_vec[u_idx[u]] = unit_costs[u]
        if u in mandatory_seeds:
            lb[u_idx[u]] = 1.0
        if u in protected_sinks:
            ub[u_idx[u]] = 0.0

    for j, e_pair in enumerate(edges):
        c_vec[n_u + j] = rho_costs[e_pair]

    rows: List[np.ndarray] = []
    rlb: List[float] = []
    rub: List[float] = []

    for j, (u, v) in enumerate(edges):
        etypes = {e.edge_type for e in pdg.edges if e.source == u and e.target == v}
        if EdgeType.UNKNOWN_UNRESOLVED in etypes or EdgeType.SHARED_STATE in etypes:
            row = np.zeros(tot, dtype=float)
            row[u_idx[u]] = 1.0
            row[u_idx[v]] = -1.0
            rows.append(row)
            rlb.append(-np.inf)
            rub.append(0.0)
        else:
            row = np.zeros(tot, dtype=float)
            row[n_u + j] = 1.0
            row[u_idx[u]] = -1.0
            row[u_idx[v]] = 1.0
            rows.append(row)
            rlb.append(0.0)
            rub.append(np.inf)

    constraints = [LinearConstraint(np.vstack(rows), rlb, rub)] if rows else []
    res = milp(c=c_vec, integrality=np.ones(tot, dtype=int), bounds=Bounds(lb, ub), constraints=constraints)
    if not res.success or res.x is None:
        return None, float("inf")
    sol = np.round(res.x).astype(int)
    sel = {u for u in pdg.unit_order if sol[u_idx[u]] == 1}
    return sel, float(np.dot(c_vec, sol))


def run_exhaustive_small_instance_optimization_comparison() -> List[Dict[str, object]]:
    """Audit Item 14: Compare Conservative LFP vs Static Additive s-t Min-Cut vs Coupled Multi-Mode MILP
    against brute-force ground-truth enumeration across 4 canonical structural topologies.
    """
    comparisons: List[Dict[str, object]] = []

    # Instance 1: High-fanout partitioned callers with 1 dynamic `*args` caller + 1 target caller + 4 protected callers
    src_1 = (
        "def fee(amount: int) -> int:\n    return (amount * 150) // 10000\n\n"
        "def retail_1(s: int) -> int:\n    return s + fee(s)\n\n"
        "def retail_2(s: int) -> int:\n    return s + fee(s) + 1\n\n"
        "def retail_3(s: int) -> int:\n    return s + fee(s) + 2\n\n"
        "def dyn_proxy(tup: tuple) -> int:\n    return fee(*tup)\n\n"
        "def batch_target(s: int) -> int:\n    return s + fee(s)\n"
    )
    instr_1 = (
        "Extend `fee` with optional `surcharge: int = 0`, update `batch_target` to pass `250`, "
        "and keep `retail_1`, `retail_2`, `retail_3` unchanged."
    )
    pdg_1 = extract_pdg(src_1, "python")
    prot_1 = extract_explicit_protected_sinks(instr_1, pdg_1)
    _, _, ev_lfp_1 = solve_minimum_cost_region(
        pdg_1, {"fee", "batch_target"}, {"fee"}, instr_1, allow_level_b_alternatives=False
    )
    mc_R1, _ = solve_static_additive_mincut_baseline(pdg_1, {"fee", "batch_target"}, prot_1)
    coup_R1, coup_st1, ev_coup_1 = solve_minimum_cost_region(
        pdg_1, {"fee", "batch_target"}, {"fee"}, instr_1, allow_level_b_alternatives=True
    )
    comparisons.append(
        {
            "instance": "1_Partitioned_Dynamic_And_Protected_Callers",
            "lfp_feasible": ev_lfp_1.is_feasible,
            "static_mincut_region": sorted(mc_R1) if mc_R1 else None,
            "static_mincut_misses_dynamic_caller": ("dyn_proxy" not in (mc_R1 or set())),
            "coupled_milp_region": sorted(coup_R1),
            "coupled_milp_strategies": {k: v.value for k, v in coup_st1.items()},
            "coupled_exhaustive_verified": "exhaustive_verified" in ev_coup_1.solver_backend,
            "exhaustive_feasible_count": ev_coup_1.exhaustive_feasible_count,
        }
    )

    # Instance 2: Non-submodular SQL Co-Mutation Disjunction (`orders_clean` -> `tax_ledger` & protected `refund_audit`)
    src_2 = (
        "WITH orders_clean AS (\n    SELECT id, amt FROM raw_orders WHERE status = 'SETTLED'\n),\n"
        "tax_ledger AS (\n    SELECT id, amt * 8 / 100 AS tax FROM orders_clean\n),\n"
        "refund_audit AS (\n    SELECT COUNT(*) AS cnt FROM orders_clean\n)\n"
        "SELECT id, tax FROM tax_ledger;\n"
    )
    instr_2 = "Include 'AUTHORIZED' orders in `tax_ledger` without changing `refund_audit`."
    pdg_2 = extract_pdg(src_2, "sql")
    prot_2 = extract_explicit_protected_sinks(instr_2, pdg_2)
    mc_R2, _ = solve_static_additive_mincut_baseline(pdg_2, {"orders_clean", "tax_ledger"}, prot_2)
    coup_R2, _, ev_coup_2 = solve_minimum_cost_region(
        pdg_2, {"orders_clean", "tax_ledger"}, set(), instr_2, allow_level_b_alternatives=True
    )
    comparisons.append(
        {
            "instance": "2_Disjunctive_SQL_CoMutation_Redirection",
            "static_mincut_region": sorted(mc_R2) if mc_R2 else None,
            "static_mincut_unsoundly_mutates_shared_producer": ("orders_clean" in (mc_R2 or set())),
            "coupled_milp_region": sorted(coup_R2),
            "coupled_exhaustive_verified": "exhaustive_verified" in ev_coup_2.solver_backend,
            "exhaustive_feasible_count": ev_coup_2.exhaustive_feasible_count,
        }
    )

    # Instance 3: Hard Infeasible Conflict (`compute_fee` breaking change into explicitly protected caller `audit_invoice`)
    src_3 = (
        "def compute_fee(a: int) -> int:\n    return a // 10\n\n"
        "def audit_invoice(a: int) -> int:\n    return a + compute_fee(a)\n"
    )
    instr_3 = (
        "Modify `compute_fee(a, region_code)` so `region_code` is a required second positional parameter "
        "(no default value), while keeping `audit_invoice` completely unchanged."
    )
    pdg_3 = extract_pdg(src_3, "python")
    coup_R3, _, ev_coup_3 = solve_minimum_cost_region(
        pdg_3, {"compute_fee"}, {"compute_fee"}, instr_3, allow_level_b_alternatives=True
    )
    comparisons.append(
        {
            "instance": "3_Infeasible_Protected_Sink_Abstention",
            "coupled_milp_feasible": ev_coup_3.is_feasible,
            "coupled_milp_status": ev_coup_3.certification_status,
            "coupled_milp_region": sorted(coup_R3),
            "infeasibility_reason": ev_coup_3.infeasibility_reason,
        }
    )

    # Instance 4: Diamond Join Consumer (`u1 -> join_view <- u2`) with candidate-refuted cut edge on `(u1, ADAPT, join_view)`
    src_4 = (
        "def u1(x: int) -> int:\n    return x + 1\n\n"
        "def u2(x: int) -> int:\n    return x + 2\n\n"
        "def join_view(x: int) -> int:\n    return u1(x) + u2(x)\n\n"
        "def sibling_u1(x: int) -> int:\n    return u1(x) * 3\n"
    )
    instr_4 = "Extend `u1` with optional parameter `k: int = 0` while preserving `sibling_u1`."
    pdg_4 = extract_pdg(src_4, "python")
    # Candidate-dependent refinement: suppose RVC on `(u1 -> join_view)` was refuted while `(u1 -> sibling_u1)` holds!
    coup_R4, coup_st4, ev_coup_4 = solve_minimum_cost_region(
        pdg_4,
        {"u1"},
        {"u1"},
        instr_4,
        refuted_cut_modes={("u1", RepairStrategy.COMPATIBLE_ADAPTER.value, "join_view")},
        allow_level_b_alternatives=True,
    )
    comparisons.append(
        {
            "instance": "4_Candidate_Refuted_Single_Edge_Partitioned_Unlock",
            "coupled_milp_region": sorted(coup_R4),
            "coupled_milp_strategies": {k: v.value for k, v in coup_st4.items()},
            "sibling_remained_frozen": ("sibling_u1" not in coup_R4),
            "coupled_exhaustive_verified": "exhaustive_verified" in ev_coup_4.solver_backend,
        }
    )

    return comparisons
