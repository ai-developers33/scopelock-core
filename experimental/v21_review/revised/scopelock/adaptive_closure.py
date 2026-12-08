"""Bounded candidate retries within a caller-authorized finite permission model.

Automatic region expansion is disabled: one failed candidate is not a universal
proof that every repair in the current region fails. Task certification requires
external policy and a caller-owned task oracle; preservation-only results remain
explicitly separate.
"""

from __future__ import annotations
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Callable, Dict, List, Optional, Set, Tuple

from .closure import AttributionResult, compute_signature_adaptive_closure
from .constrained_decoder import DecodingRejected, UnsupportedDecoding, PushdownSplicePlan, compile_splice_plan
from .pdg import ProgramDependenceGraph, extract_pdg
from .region_optimizer import (
    CostObjective,
    MinimalityCertificateEvidence,
    RepairStrategy,
    extract_explicit_protected_sinks,
    solve_minimum_cost_region,
)
from .semantic_contracts import (
    ThreeLevelVerificationReport,
    VerificationOutcome,
    verify_three_level_preservation,
)


class CounterexampleCategory(str, Enum):
    """All 10 formal counterexample categories required by Phase 3.2."""
    UNRESOLVED_CALL = "unresolved_function_call"
    SIGNATURE_INCOMPATIBILITY = "signature_incompatibility"
    MISSING_ARGUMENTS = "missing_arguments"
    TYPE_MISMATCH = "type_mismatch"
    BROKEN_SQL_COLUMN = "broken_sql_column_reference"
    IAC_DEPENDENCY_VIOLATION = "infrastructure_dependency_violation"
    PROTECTED_STATE_MODIFICATION = "protected_state_modification"
    UNEXPECTED_BEHAVIORAL_CHANGE = "unexpected_observable_behavioral_change"
    FAILED_ENGINEERING_INVARIANT = "failed_engineering_invariant"
    INVALID_CROSS_UNIT_REFERENCE = "invalid_cross_unit_reference"


@dataclass(frozen=True)
class CounterexampleRecord:
    """Structured diagnostic from failed candidate validation (Phase 3.3)."""
    cex_id: str
    iteration: int
    category: CounterexampleCategory
    is_scope_insufficiency: bool
    violated_contract: str
    failing_unit: Optional[str]
    upstream_cause_unit: Optional[str]
    witness_path: Tuple[Tuple[str, str, str], ...]
    recommended_unlock_units: Tuple[str, ...]
    refuted_cut_mode_triple: Optional[Tuple[str, str, str]]
    candidate_repair_alternatives: Tuple[str, ...]
    justification: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "cex_id": self.cex_id,
            "iteration": self.iteration,
            "category": self.category.value,
            "is_scope_insufficiency": self.is_scope_insufficiency,
            "violated_contract": self.violated_contract,
            "failing_unit": self.failing_unit,
            "upstream_cause_unit": self.upstream_cause_unit,
            "witness_path": [list(s) for s in self.witness_path],
            "recommended_unlock_units": list(self.recommended_unlock_units),
            "refuted_cut_mode_triple": list(self.refuted_cut_mode_triple) if self.refuted_cut_mode_triple else None,
            "candidate_repair_alternatives": list(self.candidate_repair_alternatives),
            "justification": self.justification,
        }


@dataclass
class AdaptiveEditResult:
    """Final output of the bounded counterexample-guided adaptive dependency closure loop."""
    status: str  # 'CERTIFIED' | 'ABSTAINED' | 'FAILED_BUDGET'
    edited_source: str
    initial_region: Set[str]
    final_region: Set[str]
    chosen_strategies: Dict[str, RepairStrategy]
    minimality_evidence: Optional[MinimalityCertificateEvidence]
    verification_report: Optional[ThreeLevelVerificationReport]
    task_oracle_passed: bool
    task_oracle_message: str
    cegar_history: List[CounterexampleRecord] = field(default_factory=list)
    iterations_used: int = 0
    total_generated_tokens: int = 0
    abstention_or_failure_reason: str = ""
    generated_token_count_complete: bool = True


def validate_expected_policy(policy: Dict[str, object], pdg: ProgramDependenceGraph) -> Dict[str, object]:
    """Validate authority supplied by the caller, never by the candidate certificate.

    This deliberately small policy format describes a frozen finite permission model.
    A task_contract_id names a caller-owned oracle; it does not make the oracle trusted.
    """
    fields = {"schema_version", "domain", "original_artifact_digest", "mandatory_edit_seeds",
              "allowed_editable_units", "protected_units", "objective_name", "interface_mutating_seeds",
              "forced_propagations", "refuted_cut_modes", "allow_level_b_alternatives", "task_contract_id"}
    if not isinstance(policy, dict) or set(policy) != fields:
        raise ValueError("Expected policy must supply exactly the scopelock.policy.v1 fields")
    if policy["schema_version"] != "scopelock.policy.v1" or policy["domain"] != pdg.domain:
        raise ValueError("Unsupported policy schema or domain mismatch")
    if policy["original_artifact_digest"] != hashlib.sha256(pdg.source_text.encode()).hexdigest():
        raise ValueError("Expected policy does not bind the original artifact")
    known = set(pdg.unit_order)
    for key in ("mandatory_edit_seeds", "allowed_editable_units", "protected_units",
                "interface_mutating_seeds", "forced_propagations"):
        val = policy[key]
        if not isinstance(val, list) or any(type(x) is not str for x in val) or len(val) != len(set(val)) or not set(val) <= known:
            raise ValueError(f"Invalid policy unit list: {key}")
    seeds, allowed, protected = (set(policy[k]) for k in ("mandatory_edit_seeds", "allowed_editable_units", "protected_units"))
    if not seeds or not seeds <= allowed or allowed & protected:
        raise ValueError("Policy seeds/allowed/protected permissions conflict")
    if not set(policy["interface_mutating_seeds"]) <= seeds or not set(policy["forced_propagations"]) <= seeds:
        raise ValueError("Policy interface/propagation seeds must be mandatory seeds")
    CostObjective(policy["objective_name"])
    if type(policy["allow_level_b_alternatives"]) is not bool:
        raise ValueError("Policy alternative flag must be a bool")
    if not isinstance(policy["task_contract_id"], str) or not policy["task_contract_id"].strip():
        raise ValueError("Policy must identify a caller-owned task contract")
    refs = policy["refuted_cut_modes"]
    if not isinstance(refs, list):
        raise ValueError("Policy refutations must be a list")
    for triple in refs:
        if not isinstance(triple, list) or len(triple) != 3 or any(type(x) is not str for x in triple):
            raise ValueError("Malformed trusted policy refutation")
        if triple[0] not in known or triple[2] not in known or triple[1] not in {x.value for x in RepairStrategy}:
            raise ValueError("Unknown trusted policy refutation")
    return json.loads(json.dumps(policy, sort_keys=True))


def policy_digest(policy: Dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(policy, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _diagnose_candidate_counterexample(
    iteration: int,
    orig_pdg: ProgramDependenceGraph,
    current_region: Set[str],
    chosen_strategies: Dict[str, RepairStrategy],
    explicit_protected_sinks: Set[str],
    vreport: ThreeLevelVerificationReport,
    contract_passed: bool,
    contract_error: str,
) -> CounterexampleRecord:
    """Classify validation failure into 1 of 10 categories & emit candidate-dependent cut-mode refinements."""
    protected_units = set(orig_pdg.unit_order) - current_region
    combined_msg = " | ".join(
        [vreport.syntax_error]
        + vreport.interface_violations
        + [str(c) for c in vreport.semantic_counterexamples]
        + ([contract_error] if not contract_passed and contract_error else [])
    )
    msg_low = combined_msg.lower()
    cex_hash = hashlib.sha256(f"{iteration}:{combined_msg}".encode("utf-8")).hexdigest()[:10]
    cex_id = f"CEX-{iteration:02d}-{cex_hash}"

    # 1. Protected-state or unauthorized span modification -> always candidate defect!
    if vreport.level1_structural_status == VerificationOutcome.VIOLATED and vreport.syntax_valid:
        bad_u = vreport.unauthorized_changed_units[0] if vreport.unauthorized_changed_units else None
        return CounterexampleRecord(
            cex_id=cex_id,
            iteration=iteration,
            category=CounterexampleCategory.PROTECTED_STATE_MODIFICATION,
            is_scope_insufficiency=False,
            violated_contract="Level-1 Frozen Span Immutability",
            failing_unit=bad_u,
            upstream_cause_unit=None,
            witness_path=(),
            recommended_unlock_units=(),
            refuted_cut_mode_triple=None,
            candidate_repair_alternatives=("retry_within_same_region_with_strict_span_splice",),
            justification="Unauthorized mutation of protected span is a generator defect, never justification for expansion.",
        )

    # 2. Interface / call-binding violation inside a frozen consumer `p_unit` calling an edited producer `cause`
    for viol in vreport.interface_violations + ([contract_error] if contract_error else []):
        v_low = viol.lower()
        named = [u for u in sorted(protected_units) if re.search(r"(?<![\w])" + re.escape(u.split(".")[-1].lower()) + r"(?![\w])", v_low)]
        downstream = [u for u in sorted(protected_units) if current_region & orig_pdg.ancestors_of(u)]
        candidates = named if named else downstream if len(downstream) == 1 else []
        for p_unit in candidates:
            short_p = p_unit.split(".")[-1].lower()
            if short_p in v_low or any(u in current_region for u in orig_pdg.ancestors_of(p_unit)):
                upstream = [u for u in sorted(current_region) if p_unit in orig_pdg.dependents_of(u)]
                if upstream and any(
                    kw in v_low
                    for kw in (
                        "positional argument", "missing", "arity", "takes ", "call site", "incompatible",
                        "no such column", "missing exported", "dangling", "attribute", "unexpected keyword",
                        "keyword-only", "positional-only", "multiple values",
                    )
                ):
                    cause = upstream[0]
                    cur_mode = chosen_strategies.get(cause, RepairStrategy.PRESERVE_INTERFACE).value
                    wpath = tuple(orig_pdg.shortest_witness_path(cause, p_unit))
                    if orig_pdg.domain == "sql" or "no such column" in v_low:
                        cat = CounterexampleCategory.BROKEN_SQL_COLUMN
                    elif orig_pdg.domain == "iac" or "dangling" in v_low or "resource" in v_low:
                        cat = CounterexampleCategory.IAC_DEPENDENCY_VIOLATION
                    elif "missing" in v_low or "passes " in v_low:
                        cat = CounterexampleCategory.MISSING_ARGUMENTS
                    else:
                        cat = CounterexampleCategory.SIGNATURE_INCOMPATIBILITY

                    # Note: if `p_unit` is in `explicit_protected_sinks`, recording `refuted_cut_mode_triple`
                    # without relaxing `O_protect` lets the coupled MILP either switch mode or certify INFEASIBILITY -> ABSTAIN!
                    rec_unlock = () if p_unit in explicit_protected_sinks else (p_unit,)
                    return CounterexampleRecord(
                        cex_id=cex_id,
                        iteration=iteration,
                        category=cat,
                        is_scope_insufficiency=True,
                        violated_contract=viol[:180],
                        failing_unit=p_unit,
                        upstream_cause_unit=cause,
                        witness_path=wpath,
                        recommended_unlock_units=rec_unlock,
                        refuted_cut_mode_triple=(cause, cur_mode, p_unit),
                        candidate_repair_alternatives=(
                            f"refute_cut_mode:({cause},{cur_mode},{p_unit})",
                            f"synthesize_compatible_adapter_in:{cause}",
                        ),
                        justification=(
                            f"Frozen consumer '{p_unit}' failed call/interface binding against '{cause}' (mode={cur_mode}) "
                            f"along {wpath}; refining coupled compatibility matrix Phi[({cause},{cur_mode},{p_unit})] = 0."
                        ),
                    )

    # 3. Domain-specific SQL / IaC downstream breakage
    if "no such column" in msg_low or ("column" in msg_low and orig_pdg.domain == "sql"):
        affected_down = [v for u in current_region for v in orig_pdg.dependents_of(u) if v in protected_units]
        if affected_down:
            target_v = sorted(affected_down)[0]
            cause_u = next(u for u in sorted(current_region) if target_v in orig_pdg.dependents_of(u))
            cur_mode = chosen_strategies.get(cause_u, RepairStrategy.PRESERVE_INTERFACE).value
            wpath = tuple(orig_pdg.shortest_witness_path(cause_u, target_v))
            return CounterexampleRecord(
                cex_id=cex_id,
                iteration=iteration,
                category=CounterexampleCategory.BROKEN_SQL_COLUMN,
                is_scope_insufficiency=True,
                violated_contract=combined_msg[:180],
                failing_unit=target_v,
                upstream_cause_unit=cause_u,
                witness_path=wpath,
                recommended_unlock_units=() if target_v in explicit_protected_sinks else (target_v,),
                refuted_cut_mode_triple=(cause_u, cur_mode, target_v),
                candidate_repair_alternatives=(f"refute_sql_cut:({cause_u},{cur_mode},{target_v})",),
                justification=f"Edited CTE '{cause_u}' altered projected column lineage consumed by '{target_v}'.",
            )
        return CounterexampleRecord(
            cex_id=cex_id,
            iteration=iteration,
            category=CounterexampleCategory.BROKEN_SQL_COLUMN,
            is_scope_insufficiency=False,
            violated_contract=combined_msg[:180],
            failing_unit=next(iter(current_region), None),
            upstream_cause_unit=None,
            witness_path=(),
            recommended_unlock_units=(),
            refuted_cut_mode_triple=None,
            candidate_repair_alternatives=("retry_sql_hole_generation",),
            justification="SQL column error localized inside already-editable CTE; retry generation within same scope.",
        )

    if "nameerror" in msg_low or "is not defined" in msg_low:
        cat = CounterexampleCategory.UNRESOLVED_CALL
    elif "typeerror" in msg_low and ("unsupported operand" in msg_low or "must be" in msg_low):
        cat = CounterexampleCategory.TYPE_MISMATCH
    elif "dangling_iac" in msg_low or (orig_pdg.domain == "iac" and "unresolved" in msg_low):
        affected_iac = [v for u in current_region for v in orig_pdg.dependents_of(u) if v in protected_units]
        if affected_iac:
            tv = sorted(affected_iac)[0]
            cu = next(u for u in sorted(current_region) if tv in orig_pdg.dependents_of(u))
            cur_mode = chosen_strategies.get(cu, RepairStrategy.PRESERVE_INTERFACE).value
            return CounterexampleRecord(
                cex_id=cex_id,
                iteration=iteration,
                category=CounterexampleCategory.IAC_DEPENDENCY_VIOLATION,
                is_scope_insufficiency=True,
                violated_contract=combined_msg[:180],
                failing_unit=tv,
                upstream_cause_unit=cu,
                witness_path=tuple(orig_pdg.shortest_witness_path(cu, tv)),
                recommended_unlock_units=() if tv in explicit_protected_sinks else (tv,),
                refuted_cut_mode_triple=(cu, cur_mode, tv),
                candidate_repair_alternatives=(f"refute_iac_cut:({cu},{cur_mode},{tv})",),
                justification=f"Modified IaC resource '{cu}' changed attribute interpolated by '{tv}'.",
            )
        cat = CounterexampleCategory.IAC_DEPENDENCY_VIOLATION
    elif vreport.semantic_counterexamples:
        first_sc = vreport.semantic_counterexamples[0]
        f_uid = str(first_sc.get("unit", ""))
        if f_uid in protected_units:
            causes = [u for u in sorted(current_region) if u in orig_pdg.ancestors_of(f_uid)]
            cause_u = causes[0] if causes else None
            return CounterexampleRecord(
                cex_id=cex_id,
                iteration=iteration,
                category=CounterexampleCategory.UNEXPECTED_BEHAVIORIORAL_CHANGE
                if False
                else CounterexampleCategory.UNEXPECTED_BEHAVIORAL_CHANGE,
                is_scope_insufficiency=False,
                violated_contract=f"Behavioral drift on frozen unit '{f_uid}': {first_sc}",
                failing_unit=f_uid,
                upstream_cause_unit=cause_u,
                witness_path=tuple(orig_pdg.shortest_witness_path(cause_u, f_uid)) if cause_u else (),
                recommended_unlock_units=(),
                refuted_cut_mode_triple=(
                    (cause_u, chosen_strategies.get(cause_u, RepairStrategy.COMPATIBLE_ADAPTER).value, f_uid)
                    if cause_u
                    else None
                ),
                candidate_repair_alternatives=("retry_preserving_adapter_contract",),
                justification=(
                    f"Frozen unit '{f_uid}' changed observable behavior via '{cause_u}'; retrying candidate repair "
                    "to satisfy Cut-Edge RVC before refuting cut mode."
                ),
            )
        cat = CounterexampleCategory.UNEXPECTED_BEHAVIORAL_CHANGE
    elif "cross" in msg_low or "reference" in msg_low:
        cat = CounterexampleCategory.INVALID_CROSS_UNIT_REFERENCE
    else:
        cat = CounterexampleCategory.FAILED_ENGINEERING_INVARIANT

    return CounterexampleRecord(
        cex_id=cex_id,
        iteration=iteration,
        category=cat,
        is_scope_insufficiency=False,
        violated_contract=combined_msg[:180],
        failing_unit=next(iter(sorted(current_region)), None),
        upstream_cause_unit=None,
        witness_path=(),
        recommended_unlock_units=(),
        refuted_cut_mode_triple=None,
        candidate_repair_alternatives=("retry_candidate_within_same_region",),
        justification="Candidate-specific implementation defect; retrying within identical authorized region.",
    )


def diagnose_counterexample(*args, **kwargs) -> CounterexampleRecord:
    """A failed candidate is evidence about that candidate, not all possible repairs."""
    diagnostic = _diagnose_candidate_counterexample(*args, **kwargs)
    return replace(diagnostic, is_scope_insufficiency=False, refuted_cut_mode_triple=None,
                   recommended_unlock_units=(), candidate_repair_alternatives=("retry_candidate_within_same_region",),
                   justification="Candidate-specific failure; no universal permission refinement is justified.")


def run_cegar_adaptive_edit(
    orig_source: str,
    domain: str,
    prompt_edit: str,
    candidate_generator: Callable[[PushdownSplicePlan, int, Optional[CounterexampleRecord]], Tuple[str, int]],
    task_oracle: Optional[Callable[[str], Tuple[bool, str]]] = None,
    sql_db_builder: Optional[Callable[[], sqlite3.Connection]] = None,
    draft_probes: Optional[Dict[str, str]] = None,
    probe_callback: Optional[Callable[[str], Optional[str]]] = None,
    objective: CostObjective = CostObjective.SOURCE_TOKENS,
    allow_level_b_optimization: bool = True,
    enable_cegar: bool = True,
    allow_abstain_on_ambiguous: bool = False,
    max_total_iterations: int = 4,
    max_local_retries_per_region: int = 1,
    prover_backend: str = "auto",
    expected_policy: Optional[Dict[str, object]] = None,
) -> AdaptiveEditResult:
    """Select a finite-model region and retry candidates without changing permission.

    Infeasible or unauthorized regions abstain. No independent universal
    necessity checker is implemented, so candidate failures cannot refute modes
    or unlock protected units. A task oracle must be caller-owned pre-delivery
    evidence, never a held-out benchmark grading suite.
    """
    pdg = extract_pdg(orig_source, domain)
    policy = validate_expected_policy(expected_policy, pdg) if expected_policy is not None else None
    attr: AttributionResult = compute_signature_adaptive_closure(
        prompt_edit=prompt_edit,
        pdg=pdg,
        draft_probes=draft_probes,
        probe_callback=probe_callback,
        allow_abstain_on_ambiguous=allow_abstain_on_ambiguous,
    )
    if attr.abstained and policy is None:
        return AdaptiveEditResult(
            status="ABSTAINED",
            edited_source=orig_source,
            initial_region=set(),
            final_region=set(),
            chosen_strategies={},
            minimality_evidence=None,
            verification_report=None,
            task_oracle_passed=False,
            task_oracle_message="",
            abstention_or_failure_reason=attr.abstention_reason,
        )

    forced_unlocked: Set[str] = set()
    forced_propagations: Set[str] = set()
    refuted_cut_modes: Set[Tuple[str, str, str]] = set()
    explicit_prot_sinks = extract_explicit_protected_sinks(prompt_edit, pdg)
    effective_seeds = set(attr.seed_units)
    interface_mutating_seeds = set(attr.interface_mutating_units)
    if policy is not None:
        effective_seeds = set(policy["mandatory_edit_seeds"])
        interface_mutating_seeds = set(policy["interface_mutating_seeds"])
        explicit_prot_sinks = set(policy["protected_units"])
        forced_propagations = set(policy["forced_propagations"])
        refuted_cut_modes = {tuple(t) for t in policy["refuted_cut_modes"]}
        objective = CostObjective(policy["objective_name"])
        allow_level_b_optimization = policy["allow_level_b_alternatives"]

    init_region, chosen_strats, min_ev = solve_minimum_cost_region(
        pdg=pdg,
        mandatory_seeds=effective_seeds,
        interface_mutating_seeds=interface_mutating_seeds,
        prompt_edit=prompt_edit,
        objective=objective,
        forced_unlocked_units=forced_unlocked,
        forced_propagations=forced_propagations,
        explicit_protected_sinks=explicit_prot_sinks,
        refuted_cut_modes=refuted_cut_modes,
        allow_level_b_alternatives=allow_level_b_optimization,
    )
    if not min_ev.is_feasible or (policy is not None and not init_region <= set(policy["allowed_editable_units"])):
        return AdaptiveEditResult(
            status="ABSTAINED",
            edited_source=orig_source,
            initial_region=set(),
            final_region=set(),
            chosen_strategies={},
            minimality_evidence=min_ev,
            verification_report=None,
            task_oracle_passed=False,
            task_oracle_message="",
            abstention_or_failure_reason=min_ev.infeasibility_reason or "Optimal region exceeds externally authorized editable units",
        )

    current_region = set(init_region)
    history: List[CounterexampleRecord] = []
    seen_candidates: Set[str] = set()
    seen_region_states: Set[Tuple[Tuple[str, ...], Tuple[Tuple[str, str], ...]]] = {
        (tuple(sorted(current_region)), tuple(sorted((k, v.value) for k, v in chosen_strats.items())))
    }
    local_retries = 0
    total_tokens = 0
    token_count_complete = True
    last_cex: Optional[CounterexampleRecord] = None
    last_source = orig_source
    last_vreport: Optional[ThreeLevelVerificationReport] = None
    last_oracle_ok = False
    last_oracle_msg = ""

    max_iters = max_total_iterations if enable_cegar else 1

    for it in range(1, max_iters + 1):
        interface_locked = {
            u for u, st in chosen_strats.items() if st == RepairStrategy.PRESERVE_INTERFACE
        }
        adapter_units = {
            u for u, st in chosen_strats.items() if st == RepairStrategy.COMPATIBLE_ADAPTER
        }
        try:
            plan = compile_splice_plan(
                pdg=pdg,
                editable_region=current_region,
                interface_locked_units=interface_locked,
                adapter_units=adapter_units,
            )
        except (DecodingRejected, UnsupportedDecoding) as exc:
            return AdaptiveEditResult(
                status="ABSTAINED", edited_source=orig_source, initial_region=init_region,
                final_region=current_region, chosen_strategies=chosen_strats, minimality_evidence=min_ev,
                verification_report=last_vreport, task_oracle_passed=False,
                task_oracle_message=f"Decoder plan unavailable: {type(exc).__name__}: {exc}",
                cegar_history=history, iterations_used=it - 1, total_generated_tokens=total_tokens,
                abstention_or_failure_reason=f"Decoder plan unavailable: {type(exc).__name__}: {exc}",
                generated_token_count_complete=token_count_complete,
            )

        try:
            cand_src, gen_toks = candidate_generator(plan, it, last_cex)
        except (DecodingRejected, UnsupportedDecoding, TimeoutError) as exc:
            # A failed generator call still consumes an attempt. Exact emitted
            # tokens are only counted if the generator supplies them explicitly;
            # otherwise the total is labelled incomplete, never reported as zero
            # cost for a failed call.
            failed_tokens = getattr(exc, "generated_tokens", None)
            if type(failed_tokens) is int and failed_tokens >= 0:
                total_tokens += failed_tokens
            else:
                token_count_complete = False
            reason = f"Candidate decoding failed: {type(exc).__name__}: {exc}"
            last_cex = CounterexampleRecord(
                cex_id=f"decode-{it}", iteration=it, category=CounterexampleCategory.FAILED_ENGINEERING_INVARIANT,
                is_scope_insufficiency=False, violated_contract=reason, failing_unit=None,
                upstream_cause_unit=None, witness_path=(), recommended_unlock_units=(), refuted_cut_mode_triple=None,
                candidate_repair_alternatives=("retry_candidate_within_same_region",),
                justification="Candidate decoding failure; no permission refinement is justified.",
            )
            history.append(last_cex)
            last_oracle_ok, last_oracle_msg = False, reason
            if isinstance(exc, (UnsupportedDecoding, TimeoutError)):
                return AdaptiveEditResult(
                    status="ABSTAINED", edited_source=orig_source, initial_region=init_region,
                    final_region=current_region, chosen_strategies=chosen_strats, minimality_evidence=min_ev,
                    verification_report=last_vreport, task_oracle_passed=False, task_oracle_message=reason,
                    cegar_history=history, iterations_used=it, total_generated_tokens=total_tokens,
                    abstention_or_failure_reason=reason, generated_token_count_complete=token_count_complete,
                )
            if not enable_cegar or it >= max_iters or local_retries >= max_local_retries_per_region:
                break
            local_retries += 1
            continue
        if type(gen_toks) is not int or gen_toks < 0:
            raise ValueError("Candidate generator must return a nonnegative integer token count")
        total_tokens += gen_toks
        last_source = cand_src

        cand_digest = hashlib.sha256(cand_src.encode("utf-8")).hexdigest()
        is_duplicate_cand = cand_digest in seen_candidates
        seen_candidates.add(cand_digest)

        vreport = verify_three_level_preservation(
            orig_source=orig_source,
            edited_source=cand_src,
            domain=domain,
            authorized_region=current_region,
            interface_locked_units=interface_locked | adapter_units,
            adapter_units=adapter_units,
            explicit_protected_sinks=explicit_prot_sinks,
            sql_db_builder=sql_db_builder,
            prover_backend=prover_backend,
        )
        last_vreport = vreport

        if task_oracle is not None and vreport.syntax_valid:
            try:
                oracle_ok, oracle_msg = task_oracle(cand_src)
                if type(oracle_ok) is not bool or type(oracle_msg) is not str:
                    raise ValueError("Task oracle must return (bool, str)")
            except Exception as exc:
                oracle_ok, oracle_msg = False, f"{type(exc).__name__}: {exc}"
        elif task_oracle is not None:
            oracle_ok, oracle_msg = False, vreport.syntax_error
        else:
            oracle_ok, oracle_msg = False, "No independent task oracle was supplied"

        last_oracle_ok = oracle_ok
        last_oracle_msg = oracle_msg

        preservation_ok = (
            vreport.syntax_valid
            and vreport.level1_structural_status == VerificationOutcome.PROVED
            and vreport.level2_interface_status == VerificationOutcome.PROVED
            and vreport.level3_semantic_status in (VerificationOutcome.PROVED, VerificationOutcome.TESTED)
        )

        if preservation_ok and (oracle_ok or task_oracle is None):
            return AdaptiveEditResult(
                status="CERTIFIED" if oracle_ok and policy is not None else "PRESERVATION_VERIFIED",
                edited_source=cand_src,
                initial_region=init_region,
                final_region=current_region,
                chosen_strategies=chosen_strats,
                minimality_evidence=min_ev,
                verification_report=vreport,
                task_oracle_passed=oracle_ok,
                task_oracle_message=oracle_msg or "Independent task oracle passed",
                cegar_history=history,
                iterations_used=it,
                total_generated_tokens=total_tokens,
                generated_token_count_complete=token_count_complete,
            )

        cex = diagnose_counterexample(
            it, pdg, current_region, chosen_strats, explicit_prot_sinks, vreport, oracle_ok, oracle_msg
        )
        history.append(cex)
        last_cex = cex

        if not enable_cegar or it >= max_iters:
            break

        # There is no independently checked universal necessity witness in this API.
        # Neither one candidate nor retry exhaustion can eliminate a repair mode.
        if is_duplicate_cand or local_retries >= max_local_retries_per_region:
            break
        local_retries += 1

    return AdaptiveEditResult(
        status="FAILED_BUDGET",
        edited_source=last_source,
        initial_region=init_region,
        final_region=current_region,
        chosen_strategies=chosen_strats,
        minimality_evidence=min_ev,
        verification_report=last_vreport,
        task_oracle_passed=last_oracle_ok,
        task_oracle_message=last_oracle_msg,
        cegar_history=history,
        iterations_used=len(history),
        total_generated_tokens=total_tokens,
        generated_token_count_complete=token_count_complete,
        abstention_or_failure_reason=(
            history[-1].violated_contract if history else "Repair budget exhausted without certification"
        ),
    )
