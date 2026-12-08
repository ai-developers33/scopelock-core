"""Phase 6: Proof-Carrying Edit Certificates & Zero-Trust Independent Certificate Verifier (Audit Items 3, 4, 5, 6, 8, 12)."""

from __future__ import annotations
import hashlib
import json
import platform
import sqlite3
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple
import scipy

from .adaptive_closure import AdaptiveEditResult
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
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def build_certificate(
    orig_source: str,
    prompt_edit: str,
    domain: str,
    edit_result: AdaptiveEditResult,
    model_id: str = "deterministic-symbolic",
    model_revision: str = "local",
    tokenizer_revision: str = "local",
) -> ProofCarryingCertificate:
    """Assemble a complete machine-readable ProofCarryingCertificate from an AdaptiveEditResult."""
    pdg = extract_pdg(orig_source, domain)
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
        and s_res == "PROVED"
        and i_res == "PROVED"
        and sem_res in ("PROVED", "TESTED", "UNKNOWN")
    ):
        final_status = f"CERTIFIED_{sem_res}"
        edited_for_cert = edit_result.edited_source
    else:
        final_status = "REJECTED"
        edited_for_cert = edit_result.edited_source

    min_ev_dict = edit_result.minimality_evidence.to_dict() if edit_result.minimality_evidence else {}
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
    )


@dataclass(frozen=True)
class IndependentAuditVerdict:
    """Result of independent zero-trust verification of a ProofCarryingCertificate."""
    valid: bool
    reasons: Tuple[str, ...]
    recomputed_status: str


class IndependentCertificateVerifier:
    """Zero-trust certificate checker running BOTH the standalone PCC micro-kernel AND coupled MILP audit."""

    def verify(
        self,
        orig_source: str,
        edited_source: str,
        prompt_edit: str,
        certificate_data: Dict[str, object],
        sql_db_builder: Optional[Callable[[], sqlite3.Connection]] = None,
        prover_backend: str = "auto",
    ) -> IndependentAuditVerdict:
        errors: List[str] = []

        # 0. Primary Trust-Minimal Proof-Carrying Code (PCC) Micro-Kernel Check (zero analyzer imports!)
        pcc_ok, pcc_errs = verify_pcc_certificate_microkernel(
            orig_source, edited_source, certificate_data, prover_backend=prover_backend
        )
        if not pcc_ok:
            errors.extend(pcc_errs)

        # 1. Verify cryptographic SHA-256 digests of Y_0, Y', and I_Delta
        if certificate_data.get("original_artifact_digest") != _sha256_text(orig_source):
            errors.append("Digest mismatch: original_artifact_digest does not match Y_0")
        if certificate_data.get("edited_artifact_digest") != _sha256_text(edited_source):
            errors.append("Digest mismatch: edited_artifact_digest does not match Y'")
        if certificate_data.get("edit_instruction_digest") != _sha256_text(prompt_edit):
            errors.append("Digest mismatch: edit_instruction_digest does not match I_Delta")

        domain = str(certificate_data.get("domain", ""))
        if domain not in ("python", "sql", "iac"):
            return IndependentAuditVerdict(False, ("Invalid or missing artifact domain",), "REJECTED")

        try:
            pdg = extract_pdg(orig_source, domain)
        except Exception as exc:
            return IndependentAuditVerdict(False, (f"Failed to parse Y_0 PDG: {exc}",), "REJECTED")

        if certificate_data.get("dependency_graph_digest") != pdg.graph_digest():
            errors.append("PDG digest mismatch: tampered or stale dependency graph")

        cert_status = str(certificate_data.get("final_certification_status", ""))
        if cert_status == "REJECTED":
            errors.append("Certificate carries REJECTED status")
            return IndependentAuditVerdict(False, tuple(errors), "REJECTED")

        explicit_prot = extract_explicit_protected_sinks(prompt_edit, pdg)
        if cert_status == "ABSTAINED":
            if orig_source != edited_source:
                errors.append("ABSTAINED certificate cannot modify original artifact")
            return IndependentAuditVerdict(len(errors) == 0, tuple(errors), "ABSTAINED" if not errors else "REJECTED")

        auth_list = list(certificate_data.get("authorized_editable_region", []))  # type: ignore[arg-type]
        auth_set = set(auth_list)
        if not auth_set or not auth_set.issubset(set(pdg.unit_order)):
            errors.append(f"Invalid authorized_editable_region: {auth_list}")
        if auth_set & explicit_prot:
            errors.append(f"Authorized region violates explicit protected sinks {sorted(auth_set & explicit_prot)}")

        seeds = set(certificate_data.get("mandatory_edit_seeds", []))  # type: ignore[arg-type]
        if not seeds or not seeds.issubset(auth_set):
            errors.append("Mandatory edit seeds are empty or not contained in authorized_editable_region")

        # 3. Independently recompute protected span digests
        expected_spans = compute_protected_spans(pdg, auth_set)
        claimed_spans = list(certificate_data.get("protected_source_spans", []))  # type: ignore[arg-type]
        if len(expected_spans) != len(claimed_spans):
            errors.append("Protected span count mismatch")
        else:
            for exp_sp, clm_sp in zip(expected_spans, claimed_spans):
                if exp_sp.sha256_digest != clm_sp.get("sha256_digest"):  # type: ignore[union-attr]
                    errors.append(f"Protected span {exp_sp.span_index} SHA-256 digest tampered")

        # 4. Independently re-verify minimum-cost evidence under the Coupled Multi-Mode MILP
        min_ev = dict(certificate_data.get("minimum_cost_evidence", {}))  # type: ignore[arg-type]
        if not min_ev:
            errors.append("Missing minimum_cost_evidence block")
        else:
            obj_str = str(min_ev.get("objective_name", CostObjective.SOURCE_TOKENS.value))
            try:
                obj_enum = CostObjective(obj_str)
            except ValueError:
                errors.append(f"Invalid cost objective: {obj_str}")
                obj_enum = CostObjective.SOURCE_TOKENS

            claimed_strats = dict(min_ev.get("chosen_strategies", {}))  # type: ignore[arg-type]
            forced_prop = {u for u, st in claimed_strats.items() if st == RepairStrategy.PROPAGATE_CALLERS.value}
            mut_seeds = {
                u for u, st in claimed_strats.items()
                if st in (RepairStrategy.PROPAGATE_CALLERS.value, RepairStrategy.COMPATIBLE_ADAPTER.value)
            }
            raw_refuted = list(min_ev.get("refuted_cut_modes", []))  # type: ignore[arg-type]
            refuted_set: Set[Tuple[str, str, str]] = {
                (str(t[0]), str(t[1]), str(t[2])) for t in raw_refuted if isinstance(t, (list, tuple)) and len(t) == 3
            }
            is_level_b = str(min_ev.get("level", "")) in ("LEVEL_B_COUPLED_SEMANTIC_CUT", "LEVEL_B_MIN_COST")

            re_R, _, re_ev = solve_minimum_cost_region(
                pdg=pdg,
                mandatory_seeds=seeds,
                interface_mutating_seeds=mut_seeds,
                prompt_edit=prompt_edit,
                objective=obj_enum,
                forced_propagations=forced_prop,
                explicit_protected_sinks=explicit_prot,
                refuted_cut_modes=refuted_set,
                allow_level_b_alternatives=is_level_b,
            )
            if not re_ev.is_feasible:
                errors.append(f"Recomputed region optimization is infeasible: {re_ev.infeasibility_reason}")
            else:
                claimed_cost = float(min_ev.get("achieved_cost", -1.0))  # type: ignore[arg-type]
                for prod_u, st_val in claimed_strats.items():
                    if prod_u in auth_set and st_val == RepairStrategy.PROPAGATE_CALLERS.value:
                        missing_c = pdg.dependents_of(prod_u) - auth_set
                        if missing_c:
                            errors.append(
                                f"Infeasible region: PROPAGATE_CALLERS on '{prod_u}' omits consumers {sorted(missing_c)}"
                            )
                if str(min_ev.get("certification_status")) == "CERTIFIED_OPTIMAL":
                    if abs(claimed_cost - re_ev.achieved_cost) > 1e-3 or re_R != auth_set:
                        errors.append(
                            f"Optimality check failed: claimed cost={claimed_cost:.4f} on {sorted(auth_set)}, "
                            f"recomputed optimal={re_ev.achieved_cost:.4f} on {sorted(re_R)}"
                        )

        # 5. Independently re-execute Level 1, Level 2, and Level 3 verification on (Y_0, Y')
        claimed_strats_all = dict(min_ev.get("chosen_strategies", {})) if min_ev else {}  # type: ignore[arg-type]
        locked_if = {
            u for u, st in claimed_strats_all.items()
            if st in (RepairStrategy.PRESERVE_INTERFACE.value, RepairStrategy.COMPATIBLE_ADAPTER.value)
        }
        adap_if = {
            u for u, st in claimed_strats_all.items()
            if st == RepairStrategy.COMPATIBLE_ADAPTER.value
        }
        vrep = verify_three_level_preservation(
            orig_source=orig_source,
            edited_source=edited_source,
            domain=domain,
            authorized_region=auth_set,
            interface_locked_units=locked_if,
            adapter_units=adap_if,
            explicit_protected_sinks=explicit_prot,
            sql_db_builder=sql_db_builder,
            prover_backend=prover_backend,
        )
        if not vrep.syntax_valid:
            errors.append(f"Edited artifact failed independent syntax parse: {vrep.syntax_error}")
        if vrep.level1_structural_status != VerificationOutcome.PROVED:
            errors.append(
                f"Independent Level-1 structural check failed; unauthorized changes: {vrep.unauthorized_changed_units}"
            )
        if not set(vrep.actual_changed_units).issubset(auth_set):
            errors.append(f"Changed units {vrep.actual_changed_units} exceed authorized region {sorted(auth_set)}")
        if list(certificate_data.get("actual_changed_units", [])) != list(vrep.actual_changed_units):
            errors.append("Certificate actual_changed_units field does not match recomputed diff")
        if vrep.level2_interface_status != VerificationOutcome.PROVED:
            errors.append(f"Independent Level-2 interface check failed: {vrep.interface_violations}")
        if vrep.level3_semantic_status == VerificationOutcome.VIOLATED:
            errors.append(f"Independent Level-3 semantic check found violation: {vrep.semantic_counterexamples}")

        expected_cert_status = f"CERTIFIED_{vrep.level3_semantic_status.value}"
        if cert_status != expected_cert_status:
            errors.append(
                f"Certification status inflation/mismatch: certificate claims '{cert_status}' "
                f"but independent verification established '{expected_cert_status}'"
            )

        return IndependentAuditVerdict(
            valid=(len(errors) == 0),
            reasons=tuple(errors),
            recomputed_status=expected_cert_status if not errors else "REJECTED",
        )
