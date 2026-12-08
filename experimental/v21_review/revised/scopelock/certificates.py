"""Policy-bound task acceptance and explicit preservation certificates.

The standalone kernel rebuilds preservation obligations. This coupled audit also
replays the finite optimizer and a caller-owned task oracle; it is not an
independent proof implementation of the optimizer or a general Python theorem.
"""

from __future__ import annotations
import hashlib
import json
import math
import platform
import sqlite3
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple
import scipy

from .adaptive_closure import AdaptiveEditResult, policy_digest, validate_expected_policy
from .pcc_microkernel import verify_pcc_certificate_microkernel
from .pdg import extract_pdg
from .region_optimizer import (
    CostObjective,
    RepairStrategy,
    extract_explicit_protected_sinks,
    solve_minimum_cost_region,
)
from .semantic_contracts import (
    VerificationOutcome,
    compute_protected_spans,
    verify_three_level_preservation,
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ProofCarryingCertificate:
    """Machine-readable Proof-Carrying Edit Certificate (v2.1 Audit-Hardened Schema)."""
    schema_version: str
    domain: str
    original_artifact_digest: str
    edited_artifact_digest: str
    edit_instruction_digest: str
    dependency_graph_digest: str
    mandatory_edit_seeds: List[str]
    authorized_editable_region: List[str]
    protected_source_spans: List[Dict[str, object]]
    minimum_cost_evidence: Dict[str, object]
    activated_dependency_constraints: List[Dict[str, object]]
    cut_edge_rvc_obligations: List[Dict[str, object]]
    cegar_refinement_history: List[Dict[str, object]]
    actual_changed_units: List[str]
    structural_verification_result: str
    interface_verification_result: str
    semantic_verification_result: str
    per_unit_semantic_outcomes: Dict[str, str]
    verification_assumptions: List[str]
    solver_and_parser_versions: Dict[str, str]
    model_and_tokenizer_revisions: Dict[str, str]
    final_certification_status: str  # 'CERTIFIED_PROVED' | 'CERTIFIED_TESTED' | 'CERTIFIED_UNKNOWN' | 'ABSTAINED' | 'REJECTED'
    authorization_policy_digest: str = ""
    task_contract_id: str = ""
    task_verification_status: str = "NOT_CHECKED"

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "domain": self.domain,
            "original_artifact_digest": self.original_artifact_digest,
            "edited_artifact_digest": self.edited_artifact_digest,
            "edit_instruction_digest": self.edit_instruction_digest,
            "dependency_graph_digest": self.dependency_graph_digest,
            "mandatory_edit_seeds": self.mandatory_edit_seeds,
            "authorized_editable_region": self.authorized_editable_region,
            "protected_source_spans": self.protected_source_spans,
            "minimum_cost_evidence": self.minimum_cost_evidence,
            "activated_dependency_constraints": self.activated_dependency_constraints,
            "cut_edge_rvc_obligations": self.cut_edge_rvc_obligations,
            "cegar_refinement_history": self.cegar_refinement_history,
            "actual_changed_units": self.actual_changed_units,
            "structural_verification_result": self.structural_verification_result,
            "interface_verification_result": self.interface_verification_result,
            "semantic_verification_result": self.semantic_verification_result,
            "per_unit_semantic_outcomes": self.per_unit_semantic_outcomes,
            "verification_assumptions": self.verification_assumptions,
            "solver_and_parser_versions": self.solver_and_parser_versions,
            "model_and_tokenizer_revisions": self.model_and_tokenizer_revisions,
            "final_certification_status": self.final_certification_status,
            "authorization_policy_digest": self.authorization_policy_digest,
            "task_contract_id": self.task_contract_id,
            "task_verification_status": self.task_verification_status,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)


def build_certificate(
    orig_source: str,
    prompt_edit: str,
    domain: str,
    edit_result: AdaptiveEditResult,
    model_id: str = "deterministic-symbolic",
    model_revision: str = "local",
    tokenizer_revision: str = "local",
    expected_policy: Optional[Dict[str, object]] = None,
) -> ProofCarryingCertificate:
    """Assemble a complete machine-readable ProofCarryingCertificate from an AdaptiveEditResult."""
    pdg = extract_pdg(orig_source, domain)
    policy = validate_expected_policy(expected_policy, pdg) if expected_policy is not None else None
    auth_region = set(edit_result.final_region)
    prot_spans = compute_protected_spans(pdg, auth_region)

    activated_edges = [
        e.to_dict()
        for e in pdg.edges
        if e.source in auth_region and e.edge_type.value != "transitive"
    ]

    vrep = edit_result.verification_report
    s_res = vrep.level1_structural_status.value if vrep else "VIOLATED"
    i_res = vrep.level2_interface_status.value if vrep else "VIOLATED"
    sem_res = vrep.level3_semantic_status.value if vrep else "VIOLATED"

    if edit_result.status == "ABSTAINED":
        final_status = "ABSTAINED"
        edited_for_cert = orig_source
    elif (
        edit_result.status == "CERTIFIED"
        and policy is not None
        and edit_result.task_oracle_passed is True
        and s_res == "PROVED"
        and i_res == "PROVED"
        and sem_res in ("PROVED", "TESTED")
    ):
        final_status = f"CERTIFIED_{sem_res}"
        edited_for_cert = edit_result.edited_source
    elif edit_result.status in ("CERTIFIED", "PRESERVATION_VERIFIED") and s_res == "PROVED" and i_res == "PROVED" and sem_res in ("PROVED", "TESTED", "UNKNOWN"):
        final_status = f"PRESERVATION_{sem_res}"
        edited_for_cert = edit_result.edited_source
    else:
        final_status = "REJECTED"
        edited_for_cert = edit_result.edited_source

    min_ev_dict = edit_result.minimality_evidence.to_dict() if edit_result.minimality_evidence else {}
    if final_status == "ABSTAINED":
        def absent_nonfinite_costs(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {k: absent_nonfinite_costs(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [absent_nonfinite_costs(v) for v in value]
            return value
        # Infeasibility has no attained finite optimum. JSON null records absence;
        # it is never accepted as a successful minimum-cost certificate.
        min_ev_dict = absent_nonfinite_costs(min_ev_dict)
    seeds = list(min_ev_dict.get("mandatory_seeds", sorted(edit_result.initial_region)))  # type: ignore[arg-type]

    z3_ver = "absent"
    try:
        import z3  # type: ignore
        z3_ver = z3.get_version_string()
    except Exception:
        pass

    return ProofCarryingCertificate(
        schema_version="scopelock.cert.v2.1",
        domain=domain,
        original_artifact_digest=_sha256_text(orig_source),
        edited_artifact_digest=_sha256_text(edited_for_cert),
        edit_instruction_digest=_sha256_text(prompt_edit),
        dependency_graph_digest=pdg.graph_digest(),
        mandatory_edit_seeds=seeds,
        authorized_editable_region=[u for u in pdg.unit_order if u in auth_region],
        protected_source_spans=[
            {
                "span_index": sp.span_index,
                "start_char": sp.start_char,
                "end_char": sp.end_char,
                "sha256_digest": sp.sha256_digest,
                "byte_length": sp.byte_length,
            }
            for sp in prot_spans
        ],
        minimum_cost_evidence=min_ev_dict,
        activated_dependency_constraints=activated_edges,
        cut_edge_rvc_obligations=([r.to_dict() for r in vrep.cut_edge_rvcs] if vrep else []),
        cegar_refinement_history=[c.to_dict() for c in edit_result.cegar_history],
        actual_changed_units=list(vrep.actual_changed_units) if vrep else [],
        structural_verification_result=s_res,
        interface_verification_result=i_res,
        semantic_verification_result=sem_res,
        per_unit_semantic_outcomes=(
            {k: v.value for k, v in vrep.per_unit_semantic_status.items()} if vrep else {}
        ),
        verification_assumptions=list(vrep.assumptions) if vrep else [],
        solver_and_parser_versions={
            "python": platform.python_version(),
            "scipy_highs": scipy.__version__,
            "z3_solver": z3_ver,
            "ast_parser": "stdlib_ast",
        },
        model_and_tokenizer_revisions={
            "model_id": model_id,
            "model_revision": model_revision,
            "tokenizer_revision": tokenizer_revision,
        },
        final_certification_status=final_status,
        authorization_policy_digest=policy_digest(policy) if policy is not None else "",
        task_contract_id=str(policy["task_contract_id"]) if policy is not None else "",
        task_verification_status="PASSED" if edit_result.task_oracle_passed is True else "NOT_CHECKED",
    )


@dataclass(frozen=True)
class IndependentAuditVerdict:
    """Result of independent zero-trust verification of a ProofCarryingCertificate."""
    valid: bool
    reasons: Tuple[str, ...]
    recomputed_status: str
    preservation_valid: bool = False
    task_success_verified: bool = False


class IndependentCertificateVerifier:
    """Certificate distrust with explicit external authority and a coupled model audit."""

    def verify(
        self,
        orig_source: str,
        edited_source: str,
        prompt_edit: str,
        certificate_data: Dict[str, object],
        sql_db_builder: Optional[Callable[[], sqlite3.Connection]] = None,
        prover_backend: str = "auto",
        expected_policy: Optional[Dict[str, object]] = None,
        task_oracle: Optional[Callable[[str], Tuple[bool, str]]] = None,
    ) -> IndependentAuditVerdict:
        """Check task success against caller-owned authority and a replayed oracle.

        The standalone kernel checks preservation only. ``valid`` here additionally
        requires externally bound permissions, complete recomputed finite-model
        evidence, and a successful independent task oracle. A digest of a policy
        embedded by the certificate producer is not an authorization source.
        """
        errors: List[str] = []
        try:
            if not isinstance(certificate_data, dict):
                raise ValueError("Certificate must be an object")
            # Reject unknown/missing normative fields, non-JSON and nonfinite values.
            if set(certificate_data) != set(ProofCarryingCertificate.__dataclass_fields__):
                raise ValueError("Incomplete or unsupported certificate schema fields")
            certificate_data = json.loads(json.dumps(certificate_data, allow_nan=False))
            if certificate_data.get("schema_version") != "scopelock.cert.v2.1":
                raise ValueError("Unsupported certificate schema_version")
            domain = certificate_data["domain"]
            if domain != "python":
                raise ValueError("Revised task certification supports Python only; SQL/IaC semantics require an independent contract implementation")
            if certificate_data["original_artifact_digest"] != _sha256_text(orig_source):
                raise ValueError("Original artifact digest mismatch")
            if certificate_data["edited_artifact_digest"] != _sha256_text(edited_source):
                raise ValueError("Edited artifact digest mismatch")
            if certificate_data["edit_instruction_digest"] != _sha256_text(prompt_edit):
                raise ValueError("Instruction digest mismatch")
            pdg = extract_pdg(orig_source, domain)
            if certificate_data["dependency_graph_digest"] != pdg.graph_digest():
                raise ValueError("Dependency graph digest mismatch")
            pcc_ok, pcc_errors = verify_pcc_certificate_microkernel(orig_source, edited_source, certificate_data, prover_backend=prover_backend)
            errors.extend(pcc_errors)
            status = certificate_data["final_certification_status"]
            if status == "ABSTAINED":
                # Abstention is not a solved task or accepted edit.
                return IndependentAuditVerdict(False, tuple(errors or ["Abstained; task was not solved"]), "ABSTAINED", pcc_ok, False)
            if expected_policy is None or task_oracle is None:
                errors.append("Task certification requires independent expected_policy and task_oracle")
                formal_status = status.replace("CERTIFIED_", "PRESERVATION_") if isinstance(status, str) else "REJECTED"
                return IndependentAuditVerdict(False, tuple(errors), formal_status if pcc_ok else "REJECTED", pcc_ok, False)
            policy = validate_expected_policy(expected_policy, pdg)
            if certificate_data["authorization_policy_digest"] != policy_digest(policy):
                raise ValueError("Certificate does not bind the independently supplied policy")
            if certificate_data["task_contract_id"] != policy["task_contract_id"]:
                raise ValueError("Task contract identity mismatch")
            if certificate_data["task_verification_status"] != "PASSED":
                errors.append("Certificate does not claim a successful independent task check")
            history = certificate_data["cegar_refinement_history"]
            if not isinstance(history, list) or any(not isinstance(item, dict) for item in history):
                raise ValueError("Malformed candidate diagnostic history")
            if any(item.get("is_scope_insufficiency") is not False or item.get("refuted_cut_mode_triple") is not None or item.get("recommended_unlock_units") != [] for item in history):
                errors.append("Candidate history claims an unsupported universal permission refinement")

            def unit_list(key):
                value = certificate_data[key]
                if not isinstance(value, list) or any(type(x) is not str for x in value) or len(set(value)) != len(value):
                    raise ValueError(f"Malformed certificate unit list {key}")
                return value

            auth = set(unit_list("authorized_editable_region"))
            seeds = set(unit_list("mandatory_edit_seeds"))
            if seeds != set(policy["mandatory_edit_seeds"]):
                errors.append("Certificate seeds differ from independent policy")
            if not seeds <= auth or not auth <= set(policy["allowed_editable_units"]) or auth & set(policy["protected_units"]):
                errors.append("Certificate edit region violates independent policy")
            if not auth or not auth <= set(pdg.unit_order):
                errors.append("Unknown or empty authorized region")
            # All optimizer inputs come from the external policy, never claimed modes.
            re_region, re_strategies, re_evidence = solve_minimum_cost_region(
                pdg=pdg, mandatory_seeds=set(policy["mandatory_edit_seeds"]),
                interface_mutating_seeds=set(policy["interface_mutating_seeds"]), prompt_edit=prompt_edit,
                objective=CostObjective(policy["objective_name"]),
                forced_propagations=set(policy["forced_propagations"]),
                explicit_protected_sinks=set(policy["protected_units"]),
                refuted_cut_modes={tuple(t) for t in policy["refuted_cut_modes"]},
                allow_level_b_alternatives=policy["allow_level_b_alternatives"],
            )
            recomputed_evidence = re_evidence.to_dict()
            claimed_evidence = certificate_data["minimum_cost_evidence"]
            if not isinstance(claimed_evidence, dict) or set(claimed_evidence) != set(recomputed_evidence):
                errors.append("Minimum-cost evidence has missing or unknown fields")
            elif json.dumps(claimed_evidence, sort_keys=True, allow_nan=False) != json.dumps(recomputed_evidence, sort_keys=True, allow_nan=False):
                errors.append("Minimum-cost evidence differs from independently recomputed model evidence")
            if not re_evidence.is_feasible or auth != re_region:
                errors.append("Claimed region is not the independently selected feasible minimum")
            locked = {u for u, mode in re_strategies.items() if mode in (RepairStrategy.PRESERVE_INTERFACE, RepairStrategy.COMPATIBLE_ADAPTER)}
            adapters = {u for u, mode in re_strategies.items() if mode == RepairStrategy.COMPATIBLE_ADAPTER}
            vrep = verify_three_level_preservation(
                orig_source, edited_source, domain, auth, interface_locked_units=locked,
                adapter_units=adapters, explicit_protected_sinks=set(policy["protected_units"]),
                sql_db_builder=sql_db_builder, prover_backend=prover_backend,
            )
            expected_spans = [{"span_index": sp.span_index, "start_char": sp.start_char,
                               "end_char": sp.end_char, "sha256_digest": sp.sha256_digest,
                               "byte_length": sp.byte_length} for sp in compute_protected_spans(pdg, auth)]
            if certificate_data["protected_source_spans"] != expected_spans:
                errors.append("Protected span evidence mismatch")
            expected_edges = [e.to_dict() for e in pdg.edges if e.source in auth and e.edge_type.value != "transitive"]
            if certificate_data["activated_dependency_constraints"] != expected_edges:
                errors.append("Activated dependency constraint evidence mismatch")
            summaries = {"structural_verification_result": vrep.level1_structural_status.value,
                         "interface_verification_result": vrep.level2_interface_status.value,
                         "semantic_verification_result": vrep.level3_semantic_status.value}
            for key, value in summaries.items():
                if certificate_data[key] != value:
                    errors.append(f"Claimed {key} differs from recomputed result")
            if not vrep.syntax_valid or vrep.level1_structural_status != VerificationOutcome.PROVED or vrep.level2_interface_status != VerificationOutcome.PROVED:
                errors.append("Independent syntax/structural/interface obligations failed")
            if vrep.level3_semantic_status not in (VerificationOutcome.PROVED, VerificationOutcome.TESTED):
                errors.append("Independent preservation is unsupported or violated")
            if unit_list("actual_changed_units") != list(vrep.actual_changed_units) or not set(vrep.actual_changed_units) <= auth:
                errors.append("Actual edit set is inconsistent with certificate or permissions")
            if certificate_data["per_unit_semantic_outcomes"] != {u: st.value for u, st in vrep.per_unit_semantic_status.items()}:
                errors.append("Per-unit preservation outcomes mismatch")
            if certificate_data["verification_assumptions"] != list(vrep.assumptions):
                errors.append("Verification assumptions differ from independent reconstruction")
            if certificate_data["cut_edge_rvc_obligations"] != [r.to_dict() for r in vrep.cut_edge_rvcs]:
                errors.append("Cut obligations differ from independent reconstruction")
            expected_status = f"CERTIFIED_{vrep.level3_semantic_status.value}"
            if status != expected_status:
                errors.append("Final certification status mismatch")
            # The caller owns the oracle and its contract identifier. It must not be
            # supplied or selected by the untrusted certificate producer.
            passed, message = task_oracle(edited_source)
            if type(passed) is not bool or type(message) is not str:
                raise ValueError("Independent task oracle must return (bool, str)")
            if not passed:
                errors.append("Independent task oracle rejected the edit: " + message)
            valid = not errors
            return IndependentAuditVerdict(valid, tuple(errors), expected_status if valid else "REJECTED", pcc_ok, valid)
        except Exception as exc:
            errors.append(f"Fail-closed certificate rejection: {type(exc).__name__}: {exc}")
            return IndependentAuditVerdict(False, tuple(errors), "REJECTED", False, False)
