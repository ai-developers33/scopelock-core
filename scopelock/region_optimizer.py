"""Exact finite edit-region search with independently recheckable certificates.

Small-model optimality is checked by complete enumeration. A larger-model Z3
optimization result is deliberately labelled FEASIBLE: the response is not an
independently checked proof of optimality. All guarantees are model-relative.
"""
from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from .dependency_constraints import FiniteRepairModel, feasibility_violations


TIE_BREAK = ["minimum_unit_count", "lexicographic_sorted_unit_ids"]


@dataclass(frozen=True)
class RegionOptimizationResult:
    region: tuple[str, ...]
    feasible: bool
    status: str
    cost: int | None
    certificate: dict
    elapsed_seconds: float

    @property
    def selected_units(self) -> tuple[str, ...]:
        return self.region

    def to_dict(self) -> dict:
        return {"region": list(self.region), "feasible": self.feasible, "status": self.status,
                "cost": self.cost, "certificate": self.certificate,
                "elapsed_seconds": self.elapsed_seconds}


def _as_model(model) -> FiniteRepairModel:
    return FiniteRepairModel.from_dict(model) if isinstance(model, dict) else model


def _closure(model: FiniteRepairModel) -> tuple[tuple[str, ...], dict[str, list[str]]]:
    adjacency = {u: [] for u in model.units}
    for edge in sorted(model.mandatory, key=lambda e: e.id):
        if edge.active:
            adjacency[edge.source].append(edge)
    witnesses = {u: [] for u in sorted(model.seeds)}
    queue = deque(witnesses)
    while queue:
        source = queue.popleft()
        for edge in adjacency[source]:
            if edge.target not in witnesses:
                witnesses[edge.target] = witnesses[source] + [edge.id]
                queue.append(edge.target)
    return tuple(sorted(witnesses)), witnesses


def certify_mandatory_closure(model: FiniteRepairModel | dict) -> dict:
    """Level A certificate only: repairs and forbidden-unit feasibility are separate."""
    model = _as_model(model)
    region, paths = _closure(model)
    return {"schema": "scopelock.region.v1", "level": "A", "status": "CERTIFIED_LEAST_CLOSED",
            "model_digest": model.model_digest, "graph_digest": model.graph_digest,
            "mandatory_seeds": sorted(model.seeds), "selected_units": list(region),
            "activated_obligations": sorted(e.id for e in model.mandatory if e.active and e.source in region),
            "witness_paths": paths, "constraint_scope": "mandatory_seed_and_implication_constraints_only",
            "full_model_violations": feasibility_violations(model, region),
            "evidence": {"kind": "closure_path_witnesses", "algorithm": "finite_worklist"}}


def _choice_evidence(model: FiniteRepairModel, region: tuple[str, ...]) -> tuple[list, list]:
    selected = set(region)
    choices, rejected = [], []
    for repair in sorted(model.repairs, key=lambda o: o.id):
        if not repair.active or not set(repair.trigger_units) <= selected:
            continue
        chosen = False
        for choice in sorted(repair.choices, key=lambda c: c.id):
            missing = sorted(set(choice.required_units) - selected)
            unlocked = sorted(set(choice.forbidden_units) & selected)
            fits = not missing and not unlocked
            if fits and not chosen:
                choices.append({"obligation_id": repair.id, "choice_id": choice.id,
                                "required_units": sorted(choice.required_units),
                                "forbidden_units": sorted(choice.forbidden_units),
                                "contract_ids": sorted(choice.contract_ids)})
                chosen = True
            else:
                rejected.append({"obligation_id": repair.id, "choice_id": choice.id,
                                 "permission_feasible": fits, "missing_required_units": missing,
                                 "unlocked_forbidden_units": unlocked,
                                 "reason": "deterministic_choice_tie_break" if fits else "permission_constraints_unsatisfied"})
    return choices, rejected


def _certificate(model, region, objective, cost, status, evidence):
    choices, rejected = _choice_evidence(model, region) if cost is not None else ([], [])
    _, paths = _closure(model)
    return {"schema": "scopelock.region.v1", "level": "B", "status": status,
            "model_digest": model.model_digest, "graph_digest": model.graph_digest,
            "mandatory_seeds": sorted(model.seeds), "selected_units": list(region),
            "activated_obligations": sorted(
                [e.id for e in model.mandatory if e.active and e.source in region] +
                [r.id for r in model.repairs if r.active and set(r.trigger_units) <= set(region)]),
            "selected_alternatives": choices, "rejected_alternatives": rejected,
            "optimization": {"objective": objective, "cost": cost, "tie_break": list(TIE_BREAK)},
            "witness_paths": paths, "evidence": evidence,
            "scope": "finite_permission_model_only; realized_repair_contracts_require_separate_verification"}


def _enumerate_optimum(model, weights):
    """Bit-mask search, distinct from the verifier's set/combinations checker."""
    units = tuple(sorted(model.units))
    bits = {u: 1 << i for i, u in enumerate(units)}
    def mask(names): return sum(bits[u] for u in names)
    seeds, forbidden = mask(model.seeds), mask(model.forbidden)
    edges = [(bits[e.source], bits[e.target]) for e in model.mandatory if e.active]
    repairs = [(mask(r.trigger_units), [(mask(c.required_units), mask(c.forbidden_units)) for c in r.choices])
               for r in model.repairs if r.active]
    best, feasible_count = None, 0
    for selection in range(1 << len(units)):
        if selection & seeds != seeds or selection & forbidden:
            continue
        if any(selection & a and not selection & b for a, b in edges):
            continue
        if any(selection & trigger == trigger and not any(
                selection & required == required and not selection & excluded for required, excluded in options)
               for trigger, options in repairs):
            continue
        feasible_count += 1
        region = tuple(u for u in units if selection & bits[u])
        key = sum(weights[u] for u in region), len(region), region
        if best is None or key < best:
            best = key
    return best, feasible_count


def _solver_feasible(model, weights, timeout_ms):
    try:
        import z3
    except ImportError:
        return None, {"kind": "unavailable", "reason": "z3-solver is not installed"}
    units = tuple(sorted(model.units))
    variables = {u: z3.Bool("region_" + str(i)) for i, u in enumerate(units)}
    solver = z3.Optimize()
    solver.set(timeout=timeout_ms, priority="lex")
    solver.add(*(variables[u] for u in model.seeds))
    solver.add(*(z3.Not(variables[u]) for u in model.forbidden))
    for edge in model.mandatory:
        if edge.active:
            solver.add(z3.Implies(variables[edge.source], variables[edge.target]))
    for repair in model.repairs:
        if repair.active:
            options = [z3.And(*(list(variables[u] for u in c.required_units) +
                                list(z3.Not(variables[u]) for u in c.forbidden_units))) for c in repair.choices]
            solver.add(z3.Implies(z3.And(*(variables[u] for u in repair.trigger_units)), z3.Or(*options)))
    solver.minimize(z3.Sum(*(z3.If(variables[u], weights[u], 0) for u in units)))
    solver.minimize(z3.Sum(*(z3.If(variables[u], 1, 0) for u in units)))
    # For equal cardinalities, preferring earlier included identifiers implements
    # lexicographic ordering of sorted identifier tuples.
    solver.maximize(z3.Sum(*(z3.If(variables[u], 1 << (len(units) - i - 1), 0)
                             for i, u in enumerate(units))))
    answer = solver.check()
    evidence = {"kind": "solver_feasible", "solver": "z3.Optimize", "solver_version": z3.get_version_string(),
                "solver_response": str(answer), "timeout_ms": timeout_ms,
                "independently_checked_optimality_proof": False}
    if answer != z3.sat:
        evidence["reason"] = "No independently certified feasible witness; UNSAT is not treated as a checked proof"
        return None, evidence
    solution = solver.model()
    region = tuple(u for u in units if z3.is_true(solution.eval(variables[u], model_completion=True)))
    if feasibility_violations(model, region):
        raise RuntimeError("Solver returned an invalid permission witness")
    return (sum(weights[u] for u in region), len(region), region), evidence


def optimize_region(model: FiniteRepairModel | dict, objective: str = "units", enumeration_limit: int = 20,
                    solver_timeout_ms: int = 5000) -> RegionOptimizationResult:
    started = time.perf_counter()
    model = _as_model(model)
    if type(enumeration_limit) is not int or not 0 <= enumeration_limit <= 24:
        raise ValueError("Enumeration limit must be an integer in [0, 24]")
    if type(solver_timeout_ms) is not int or solver_timeout_ms < 1:
        raise ValueError("Solver timeout must be a positive integer")
    weights = model.weights(objective)
    if len(model.units) <= enumeration_limit:
        best, feasible_count = _enumerate_optimum(model, weights)
        evidence = {"kind": "exhaustive_enumeration", "checked_subsets": 1 << len(model.units),
                    "feasible_subsets": feasible_count, "variable_order": sorted(model.units),
                    "independent_recheck_required": True}
        status = "CERTIFIED_OPTIMAL" if best is not None else "CERTIFIED_INFEASIBLE"
    else:
        best, evidence = _solver_feasible(model, weights, solver_timeout_ms)
        status = "FEASIBLE" if best is not None else "UNKNOWN"
    region, cost = (best[2], best[0]) if best is not None else ((), None)
    certificate = _certificate(model, region, objective, cost, status, evidence)
    return RegionOptimizationResult(region, best is not None, status, cost, certificate, time.perf_counter() - started)


def verify_region_certificate(model: FiniteRepairModel | dict, certificate: dict,
                              enumeration_limit: int = 20) -> dict:
    """Recompute validity without trusting optimizer status, cost or solver claims.

For small instances the checker enumerates combinations using a separate
constraint predicate, not the optimizer's bit-mask search. There is no proof
import interface that treats a claimed SMT UNSAT result as sufficient evidence.
"""
    errors = []
    try:
        model = _as_model(model)
        if type(enumeration_limit) is not int or not 0 <= enumeration_limit <= 24:
            raise ValueError("Invalid enumeration limit")
        if certificate.get("schema") != "scopelock.region.v1": errors.append("unsupported certificate schema")
        if certificate.get("model_digest") != model.model_digest: errors.append("model digest mismatch")
        if certificate.get("graph_digest") != model.graph_digest: errors.append("graph digest mismatch")
        if certificate.get("mandatory_seeds") != sorted(model.seeds): errors.append("seed mismatch")
        region_list = certificate["selected_units"]
        if not isinstance(region_list, list) or any(not isinstance(u, str) for u in region_list):
            raise ValueError("Selected units must be a list of strings")
        if region_list != sorted(set(region_list)): errors.append("selected units are not sorted and unique")
        region = set(region_list)
        if not region <= set(model.units): errors.append("unknown selected units")
        paths = certificate["witness_paths"]
        active_edges = {edge.id: edge for edge in model.mandatory if edge.active}
        # A seed-containing closed witness set whose every member has a valid
        # seed path is exactly the least closure. This checks the proof directly
        # without invoking the generator's reachability routine.
        reachable = set(paths)
        if not set(model.seeds) <= reachable or not reachable <= set(model.units):
            errors.append("mandatory inclusion witness set mismatch")
        if any(e.source in reachable and e.target not in reachable for e in active_edges.values()):
            errors.append("mandatory witness set is not closed")
        for unit, path in paths.items():
            if not isinstance(path, list): raise ValueError("Witness path must be a list")
            if unit in model.seeds:
                if path: errors.append("seed witness must have an empty path")
                continue
            if not path or any(edge_id not in active_edges for edge_id in path):
                errors.append("invalid mandatory witness path")
                continue
            chain = [active_edges[edge_id] for edge_id in path]
            if chain[0].source not in model.seeds or chain[-1].target != unit or any(
                    a.target != b.source for a, b in zip(chain, chain[1:])):
                errors.append("disconnected mandatory witness path")
            vertices = [chain[0].source] + [edge.target for edge in chain]
            if len(vertices) != len(set(vertices)):
                errors.append("mandatory witness path contains a cycle")
        if certificate.get("level") == "A":
            if certificate.get("status") != "CERTIFIED_LEAST_CLOSED": errors.append("invalid Level A status")
            if certificate.get("constraint_scope") != "mandatory_seed_and_implication_constraints_only":
                errors.append("invalid Level A constraint scope")
            if region != reachable: errors.append("not the least mandatory closure")
            expected_active = sorted(e.id for e in active_edges.values() if e.source in region)
            if certificate.get("activated_obligations") != expected_active: errors.append("activated obligation mismatch")
            if certificate.get("full_model_violations") != feasibility_violations(model, region):
                errors.append("full-model limitation mismatch")
            if certificate.get("evidence") != {"kind": "closure_path_witnesses", "algorithm": "finite_worklist"}:
                errors.append("invalid closure evidence kind")
            return {"valid": not errors, "status": "INVALID" if errors else "CERTIFIED_LEAST_CLOSED", "errors": errors}
        if certificate.get("level") != "B": errors.append("unknown certificate level")
        objective = certificate["optimization"]["objective"]
        weights = model.weights(objective)
        if certificate["optimization"].get("tie_break") != TIE_BREAK: errors.append("unsupported tie break")
        status = certificate.get("status")
        if status not in ("CERTIFIED_OPTIMAL", "CERTIFIED_INFEASIBLE", "FEASIBLE", "UNKNOWN"):
            errors.append("invalid optimization status")
        def accepts(chosen):
            if not set(model.seeds).issubset(chosen) or not chosen.isdisjoint(model.forbidden): return False
            for edge in model.mandatory:
                if edge.active and edge.source in chosen and edge.target not in chosen: return False
            for obligation in model.repairs:
                if obligation.active and all(u in chosen for u in obligation.trigger_units):
                    if not any(all(u in chosen for u in c.required_units) and
                               all(u not in chosen for u in c.forbidden_units) for c in obligation.choices): return False
            return True
        evidence = certificate["evidence"]
        if status in ("CERTIFIED_OPTIMAL", "FEASIBLE"):
            if not accepts(region): errors.append("infeasible selected region")
            if certificate["optimization"].get("cost") != sum(weights[u] for u in region): errors.append("cost mismatch")
            selected, rejected = _choice_evidence(model, tuple(sorted(region)))
            if certificate.get("selected_alternatives") != selected: errors.append("selected alternative witness mismatch")
            if certificate.get("rejected_alternatives") != rejected: errors.append("rejected alternative evidence mismatch")
        elif region or certificate["optimization"].get("cost") is not None:
            errors.append("non-feasible result contains a selected region or cost")
        expected_active = sorted([e.id for e in active_edges.values() if e.source in region] +
                                 [r.id for r in model.repairs if r.active and set(r.trigger_units) <= region])
        if certificate.get("activated_obligations") != expected_active: errors.append("activated obligation mismatch")
        if status in ("CERTIFIED_OPTIMAL", "CERTIFIED_INFEASIBLE"):
            if len(model.units) > enumeration_limit:
                errors.append("optimality proof exceeds independent enumeration budget")
            elif evidence.get("kind") != "exhaustive_enumeration":
                errors.append("no independently checkable optimality evidence")
            else:
                best, count = None, 0
                ordered = sorted(model.units)
                for size in range(len(ordered) + 1):
                    for combination in itertools.combinations(ordered, size):
                        if accepts(set(combination)):
                            count += 1
                            key = sum(weights[u] for u in combination), size, combination
                            if best is None or key < best: best = key
                if evidence.get("checked_subsets") != 1 << len(ordered) or evidence.get("feasible_subsets") != count:
                    errors.append("enumeration coverage mismatch")
                if evidence.get("variable_order") != ordered: errors.append("enumeration variable order mismatch")
                if status == "CERTIFIED_INFEASIBLE" and best is not None: errors.append("false infeasibility claim")
                if status == "CERTIFIED_OPTIMAL" and (best is None or best != (
                        sum(weights[u] for u in region), len(region), tuple(sorted(region)))):
                    errors.append("a better feasible region exists")
        elif status == "FEASIBLE":
            if evidence.get("kind") != "solver_feasible" or evidence.get("independently_checked_optimality_proof") is not False:
                errors.append("solver feasibility evidence mislabeled")
        elif status == "UNKNOWN":
            # UNKNOWN is a valid abstention report, never positive feasibility evidence.
            if evidence.get("kind") not in ("solver_feasible", "unavailable"):
                errors.append("invalid unknown-result evidence")
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        errors.append("malformed certificate or model: " + str(exc))
    return {"valid": not errors, "status": "INVALID" if errors else certificate.get("status"), "errors": errors}
