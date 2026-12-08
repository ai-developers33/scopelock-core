"""Independent edit-certificate verification against an external specification.

Usage: python -m scopelock.verifier --certificate cert.json --original before.py
       --edited after.py --instruction instruction.txt --spec specification.json
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from .certificates import protected_spans, text_digest
from .dependency_constraints import FiniteRepairModel, digest, feasibility_violations
from .pdg import extract_pdg
from .region_optimizer import verify_region_certificate
from .semantic_contracts import VerificationResult, combine_results, verify_contracts
from .verification.python_verifier import check_static_calls, interface_inventory


def _structural(original, edited, graph, candidate, region, certificate):
    errors = []
    if not region <= set(graph.units):
        return VerificationResult("VIOLATED", "exact_span_reconstruction", evidence={"errors": ["Unknown editable units"]})
    replacements = certificate.get("unit_replacements", {})
    if set(replacements) != region or any(not isinstance(v, str) for v in replacements.values()):
        return VerificationResult("VIOLATED", "exact_span_reconstruction", evidence={"errors": ["Replacement keys do not match authorized region"]})
    if set(candidate.units) != set(graph.units):
        errors.append("Structural unit identities changed or a new unit escaped its hole")
    cursor, pieces = 0, []
    intervals = sorted((graph.units[u].start_char, graph.units[u].end_char, u) for u in region)
    for start, end, unit in intervals:
        if not cursor <= start < end <= len(original):
            errors.append("Overlapping/out-of-range source interval"); break
        replacement = replacements[unit]
        if unit not in candidate.units or candidate.units[unit].source_text != replacement:
            errors.append("Replacement does not match its complete parsed candidate unit: " + unit)
        pieces.extend([original[cursor:start], replacement]); cursor = end
    pieces.append(original[cursor:])
    if "".join(pieces) != edited:
        errors.append("Edited artifact is not exact authorized replacement plus copied protected spans")
    expected_spans = protected_spans(original, graph, region)
    if certificate.get("protected_source_spans") != expected_spans:
        errors.append("Protected source-span metadata is incorrect")
    changed = sorted(u for u in region if replacements[u] != graph.units[u].source_text)
    if certificate.get("actual_changed_units") != changed:
        errors.append("Actual changed-unit list is incorrect")
    return VerificationResult("VIOLATED" if errors else "PROVED", "exact_span_reconstruction",
                              ["UTF-8 text artifacts and stable extracted unit identities; renamed/removed units are outside this certificate schema.",
                               "A byte-preservation proof is not a behavioral-equivalence proof."],
                              {"errors": errors, "protected_span_count": len(expected_spans),
                               "protected_bytes": sum(s["end_byte"] - s["start_byte"] for s in expected_spans),
                               "actual_changed_units": changed})


def _interfaces(original, edited, graph, candidate, region):
    protected = sorted(set(graph.units) - region)
    changes = [u for u in protected if u not in candidate.units or graph.units[u].signature_repr != candidate.units[u].signature_repr]
    unresolved = [e.to_dict() for e in candidate.unresolved_dependencies]
    call_errors = []
    if graph.domain == "python":
        before, after = interface_inventory(original), interface_inventory(edited)
        changes += [u for u in protected if before.get(u) != after.get(u)]
        call_errors, dynamic = check_static_calls(edited)
        unresolved += dynamic
    status = "VIOLATED" if changes or call_errors else "UNKNOWN" if unresolved else "PROVED"
    return VerificationResult(status, "declared_static_interface_checks",
                              ["Protected declaration interfaces and statically resolved in-module call bindings only.",
                               "Unresolved/external calls and dynamic argument expansions are not silently treated as compatible."],
                              {"protected_units": protected, "changed_interfaces": sorted(set(changes)),
                               "incompatible_calls": call_errors, "unresolved": unresolved})


def _cost_provenance(model, graph, objective, tokenizer=None):
    if objective == "units":
        return {"status": "PROVED", "method": "one_per_source_unit"}
    if objective == "source_bytes":
        expected = {u: len(graph.units[u].source_text.encode("utf-8")) for u in model.units}
        return {"status": "PROVED" if model.weights(objective) == expected else "VIOLATED",
                "method": "recomputed_utf8_bytes", "expected": expected}
    if objective == "source_tokens":
        if tokenizer is None:
            return {"status": "UNKNOWN", "method": "tokenizer_not_supplied",
                    "note": "Optimality still concerns the bound declared integer cost map; actual source-token counts were not independently recomputed."}
        expected = {u: len(tokenizer.encode(graph.units[u].source_text, add_special_tokens=False)) for u in model.units}
        return {"status": "PROVED" if model.weights(objective) == expected else "VIOLATED",
                "method": "recomputed_supplied_tokenizer", "expected": expected}
    return {"status": "PROVED", "method": "externally_declared_weights",
            "note": "Risk/criticality weights are normative inputs, not empirically established measurements."}


def _decoding_membership(spec, certificate, graph, region):
    if "decoding_constraints" not in spec:
        return {"status": "UNKNOWN", "required": False,
                "reason": "No normative decoding-grammar obligations were supplied; no constrained-generation claim is established."}
    obligations = spec["decoding_constraints"]
    if not isinstance(obligations, dict):
        raise ValueError("Decoding obligations must be a mapping")
    if spec.get('refinement_catalogs'):
        if not region <= set(obligations) <= set(graph.units):
            raise ValueError("Refinement decoding obligations must cover every currently authorized hole")
        obligations = {u: obligations[u] for u in region}
    elif set(obligations) != region:
        raise ValueError("Decoding obligations must cover exactly the authorized editable holes")
    from .constrained_decoder import validate_bound_completion
    results = {}
    for unit, declaration in obligations.items():
        if not isinstance(declaration, dict) or set(declaration) - {"constraints", "grammar_only"}:
            raise ValueError("Malformed normative decoding obligation")
        if not isinstance(declaration.get("constraints", {}), dict) or type(declaration.get("grammar_only", False)) is not bool:
            raise ValueError("Invalid decoding constraints or grammar_only flag")
        try:
            result = validate_bound_completion(graph.units[unit].source_text,
                                               certificate["unit_replacements"][unit], graph.domain, [unit],
                                               constraints=declaration.get("constraints", {}),
                                               grammar_only=declaration.get("grammar_only", False))
        except (RuntimeError, ValueError, SyntaxError, ImportError) as exc:
            result = {"status": "UNKNOWN", "error": str(exc)}
        claimed = certificate.get("decoding", {}).get("holes", {}).get(unit, {}).get("grammar")
        if claimed is not None and "grammar" in result:
            for field in ("grammar_sha256", "constraints_sha256"):
                if claimed.get(field) != result["grammar"][field]:
                    result = {"status": "VIOLATED", "error": "Recorded grammar differs from reconstructed normative grammar"}
                    break
        results[unit] = result
    statuses = {r["status"] for r in results.values()}
    return {"status": "VIOLATED" if "VIOLATED" in statuses else "UNKNOWN" if "UNKNOWN" in statuses else "PROVED",
            "required": True, "holes": results,
            "property": "Reconstructed grammar membership and declared unit constraints, not historical proof that logits were masked."}


def verify_candidate_layers(original, edited, domain, region, contracts, graph_context=None,
                            decoding_constraints=None, oracle_python=None):
    """Validate a candidate without assuming a region optimizer or certificate.

    This is the candidate-specific predicate for adaptive retries. It establishes
    no scope-necessity claim and cannot issue a minimum-cost certificate.
    """
    region = set(region)
    try:
        if domain == "python":
            compile(original, '<original-artifact>', 'exec')
            compile(edited, '<edited-artifact>', 'exec')
        graph = extract_pdg(original, domain, context=graph_context or {})
        candidate = extract_pdg(edited, domain, context=graph_context or {})
        replacements = {u: candidate.units[u].source_text for u in region if u in candidate.units}
        metadata = {"unit_replacements": replacements,
                    "protected_source_spans": protected_spans(original, graph, region),
                    "actual_changed_units": sorted(u for u in replacements if replacements[u] != graph.units[u].source_text)}
        structural = _structural(original, edited, graph, candidate, region, metadata)
        interfaces = _interfaces(original, edited, graph, candidate, region)
        results = verify_contracts(original, edited, domain, contracts, oracle_python=oracle_python)
        semantic = combine_results([r for r in results if r.evidence['role'] == 'preservation'], 'declared_protected_observations')
        target = combine_results([r for r in results if r.evidence['role'] == 'target'], 'declared_target_behavior')
        repair_checks = [r for r in results if r.evidence['role'] == 'repair']
        repairs = combine_results(repair_checks, 'supplied_repair_contracts') if repair_checks else VerificationResult('PROVED', 'no_supplied_repair_contracts')
        spec = {} if decoding_constraints is None else {"decoding_constraints": decoding_constraints}
        decoding = _decoding_membership(spec, metadata, graph, region)
        checked = [structural, interfaces, semantic, target, repairs]
        accepted = (all(r.status in {"PROVED", "TESTED"} for r in checked) and structural.status == "PROVED"
                    and not graph.unresolved_dependencies and (not decoding['required'] or decoding['status'] == 'PROVED'))
        return {"accepted": accepted, "structural": structural.to_dict(), "interface": interfaces.to_dict(),
                "semantic": semantic.to_dict(), "target": target.to_dict(), "decoding_membership": decoding,
                "repairs": repairs.to_dict(),
                "counterexamples": [c for r in results for c in r.counterexamples],
                "graph_unresolved_count": len(graph.unresolved_dependencies)}
    except (ValueError, SyntaxError, KeyError, TypeError) as exc:
        bad = VerificationResult("VIOLATED", "candidate_parse_or_scope", evidence={"error": type(exc).__name__ + ": " + str(exc)})
        unknown = VerificationResult("UNKNOWN", "not_reached")
        return {"accepted": False, "structural": bad.to_dict(), "interface": unknown.to_dict(),
                "semantic": unknown.to_dict(), "target": unknown.to_dict(),
                "repairs": unknown.to_dict(),
                "decoding_membership": {"status": "UNKNOWN", "required": decoding_constraints is not None},
                "counterexamples": [{"counterexample_id": "candidate:syntax_or_scope", "category": "syntax_error",
                                      "contract_id": "candidate_structure", "affected_units": sorted(region),
                                      "evidence": bad.evidence, "scope_necessity": "candidate_specific"}]}


def candidate_validation_outcome(original, edited, domain, region, contracts, **kwargs):
    """Adapter returning adaptive_closure.ValidationOutcome without scope expansion."""
    from .counterexamples import Counterexample, ValidationOutcome
    report = verify_candidate_layers(original, edited, domain, region, contracts, **kwargs)
    examples = [Counterexample.from_dict(c) for c in report['counterexamples']]
    if not report['accepted'] and not examples:
        bad_layers = {k: report[k] for k in ('structural', 'interface', 'semantic', 'target', 'repairs')
                      if report[k]['status'] in {'VIOLATED', 'UNKNOWN'}}
        examples.append(Counterexample('candidate:unmet_obligation', 'unsupported_verification',
                                       'candidate_validation', tuple(sorted(region)),
                                       evidence={'layers': bad_layers, 'decoding': report['decoding_membership']}))
    combined_semantic = combine_results([VerificationResult(**report[k]) for k in ('semantic', 'target', 'repairs')])
    return ValidationOutcome(report['accepted'], tuple(examples), report['structural']['status'],
                             report['interface']['status'], combined_semantic.status, report)


def verify_edit_certificate(certificate: dict, original: str, edited: str, instruction: str,
                            expected_contracts=None, expected_spec=None, oracle_python=None,
                            tokenizer=None, enumeration_limit=20) -> dict:
    errors, warnings = [], []
    verification = {}
    def fail(message): errors.append(message)
    try:
        if not isinstance(certificate, dict) or certificate.get("schema") != "scopelock.edit-certificate.v2":
            raise ValueError("Unsupported or malformed certificate schema")
        for key, text in (("original_artifact_sha256", original), ("edited_artifact_sha256", edited), ("edit_instruction_sha256", instruction)):
            if certificate.get(key) != text_digest(text): fail("Digest mismatch: " + key)
        spec_bound = expected_spec is not None
        if expected_spec is None:
            warnings.append("A normative external specification was not supplied; certificate declarations are not authority.")
            expected_spec = {"contracts": expected_contracts if expected_contracts is not None else certificate.get("contracts", []),
                             "mandatory_seeds": certificate.get("mandatory_seeds", []),
                             "dependency_conditions": {}, "graph_context": {}}
        elif not all(k in expected_spec for k in ("contracts", "mandatory_seeds")):
            raise ValueError("External specification must bind contracts and mandatory seeds")
        allowed_spec_fields = {"schema", "domain", "objective", "contracts", "mandatory_seeds", "region_model",
                               "graph_context", "dependency_conditions", "decoding_constraints", "metadata", "refinement_catalogs"}
        if set(expected_spec) - allowed_spec_fields:
            raise ValueError("Unsupported normative specification fields: " + ", ".join(sorted(set(expected_spec) - allowed_spec_fields)))
        if "schema" in expected_spec and expected_spec["schema"] != "scopelock.specification.v2":
            raise ValueError("Unsupported normative specification schema")
        if spec_bound and certificate.get("specification_sha256") != digest(expected_spec): fail("External specification digest mismatch")
        contracts = expected_spec["contracts"]
        if certificate.get("contracts_sha256") != digest(contracts) or certificate.get("contracts") != contracts:
            fail("Certificate contracts differ from the normative specification")
        context = expected_spec.get("graph_context", {})
        if certificate.get("graph_context") != context: fail("Dependency context differs from external specification")
        domain = certificate["domain"]
        if "domain" in expected_spec and expected_spec["domain"] != domain:
            fail("Artifact domain differs from normative specification")
        if domain == "python":
            # AST extraction is not full Python static validation. Validate both
            # artifacts even when contracts are finite tests or no function is
            # symbolically reached; never certify compiler-invalid Python.
            compile(original, '<original-artifact>', 'exec')
            compile(edited, '<edited-artifact>', 'exec')
        graph = extract_pdg(original, domain, context=context)
        candidate = extract_pdg(edited, domain, context=context)
        if certificate.get("dependency_graph_sha256") != graph.digest(): fail("Recomputed dependency graph digest mismatch")
        if digest(certificate.get("dependency_graph")) != digest(graph.to_dict()): fail("Serialized dependency graph is missing or changed")
        model = FiniteRepairModel.from_dict(certificate["region_model"])
        if model.graph_digest != graph.digest(): fail("Finite repair model is bound to a different dependency graph")
        if set(model.units) != set(graph.units): fail("Finite repair model omits or invents source units")
        seeds = sorted(expected_spec["mandatory_seeds"])
        if certificate.get("mandatory_seeds") != seeds or sorted(model.seeds) != seeds:
            fail("Mandatory seeds differ from the normative specification")
        external_model = expected_spec.get("region_model")
        refinement = {"status": "PROVED", "method": "no_authorized_scope_refinement", "refinement_count": 0}
        represented = {(e.source, e.target, e.activation_condition) for e in model.mandatory if e.active}
        conditions = expected_spec.get("dependency_conditions", {})
        required_edges = [e for e in graph.edges if e.resolved and e.mandatory and conditions.get(e.activation_condition, True)]
        omitted = [e.to_dict() for e in required_edges if (e.source, e.target, e.activation_condition) not in represented]
        if external_model is not None:
            from .refinement_evidence import replay_refinements
            refinement = replay_refinements(original, edited, domain, expected_spec,
                                             certificate.get('counterexample_refinement_history', []), model,
                                             oracle_python=oracle_python)
            if omitted:
                warnings.append("External finite model overrides conservative dependencies; guarantees are conditional on those declared repair obligations.")
        elif omitted:
            fail("Model omits active extracted dependencies without an authoritative alternative-repair specification")
        if external_model is None and expected_spec.get('refinement_catalogs'):
            fail("Refinement catalogs require an original normative finite region model")
        if external_model is None and any(isinstance(e, dict) and e.get('decision') == 'refine'
                                          for e in certificate.get('counterexample_refinement_history', [])):
            fail("Scope refinement has no original external finite-model authority")
        required_assumptions = set(graph.assumptions) | set(model.assumptions) | set(refinement.get('assumptions', []))
        if not required_assumptions <= set(certificate.get('verification_assumptions', [])):
            fail('Certificate omits an applicable dependency, model or finite-catalog assumption')
        selected = certificate["authorized_editable_region"]
        if not isinstance(selected, list) or any(not isinstance(u, str) for u in selected) or len(selected) != len(set(selected)):
            raise ValueError("Malformed authorized region")
        region = set(selected)
        minimum = certificate["minimum_cost_evidence"]
        region_check = verify_region_certificate(model, minimum, enumeration_limit=enumeration_limit)
        if not region_check["valid"]: fail("Minimality evidence invalid: " + "; ".join(region_check["errors"]))
        if minimum.get("selected_units") != sorted(region): fail("Region differs from minimum-cost evidence")
        if certificate.get("activated_dependency_constraints") != minimum.get("activated_obligations", []):
            fail("Activated-obligation list differs from checked certificate")
        problems = feasibility_violations(model, region)
        if problems: fail("Actual region is infeasible: " + "; ".join(problems))
        if region_check["status"] in {"UNKNOWN", "CERTIFIED_INFEASIBLE", "INVALID"}:
            fail("Region evidence does not establish a feasible edit permission")
        structural = _structural(original, edited, graph, candidate, region, certificate)
        interfaces = _interfaces(original, edited, graph, candidate, region)
        results = verify_contracts(original, edited, domain, contracts, oracle_python=oracle_python)
        semantic = combine_results([r for r in results if r.evidence["role"] == "preservation"], "declared_protected_observations")
        target = combine_results([r for r in results if r.evidence["role"] == "target"], "declared_target_behavior")
        by_id = {r.evidence["contract_id"]: r for r in results}
        choice_results = []
        for choice in minimum.get("selected_alternatives", []):
            ids = choice.get("contract_ids", [])
            if not ids or any(i not in by_id for i in ids):
                choice_results.append(VerificationResult("UNKNOWN", "realized_repair_obligation",
                                                         evidence={"choice": choice, "reason": "No complete realized-repair contracts"}))
            else:
                checked = combine_results([by_id[i] for i in ids], "realized_repair_obligation")
                checked.evidence["choice"] = choice
                choice_results.append(checked)
        repairs = combine_results(choice_results, "realized_alternative_repairs") if choice_results else VerificationResult("PROVED", "no_activated_alternative_repairs")
        objective = minimum.get("optimization", {}).get("objective", "units")
        if "objective" in expected_spec and expected_spec["objective"] != objective:
            fail("Optimization objective differs from normative specification")
        provenance = _cost_provenance(model, graph, objective, tokenizer)
        decoding = _decoding_membership(expected_spec, certificate, graph, region)
        verification = {"structural": structural.to_dict(), "interface": interfaces.to_dict(),
                        "semantic": semantic.to_dict(), "target": target.to_dict(), "realized_repairs": repairs.to_dict(),
                        "region": region_check, "objective_provenance": provenance,
                        "refinement": refinement,
                        "decoding_membership": decoding,
                        "dependency_model": {"graph_complete_for_declared_fragment": graph.complete_for_fragment,
                                             "unresolved_count": len(graph.unresolved_dependencies),
                                             "unresolved_dependencies": [e.to_dict() for e in graph.unresolved_dependencies],
                                             "conservative_edges_overridden_by_external_model": omitted,
                                             "authority": "external_declared_finite_model" if external_model is not None else "recomputed_conservative_model"},
                        "specification_bound": spec_bound,
                        "history_and_masking": {"status": "UNKNOWN", "reason": "Generation history and logit-mask telemetry are not authenticated by a final-artifact certificate."}}
        protected = set(graph.units) - region
        observed = {c["unit"] for c in contracts if c["role"] == "preservation" and "unit" in c}
        verification["semantic"]["evidence"]["coverage"] = {
            "protected_unit_count": len(protected), "named_protected_units_with_contracts": sorted(observed & protected),
            "named_unit_fraction": len(observed & protected) / len(protected) if protected else None,
            "scope": "Named observations only; path/query contracts may span multiple units and are not counted as per-unit coverage."}
        checked = [structural, interfaces, semantic, target, repairs]
        if any(r.status == "VIOLATED" for r in checked) or provenance["status"] == "VIOLATED" or decoding["status"] == "VIOLATED":
            fail("At least one recomputed structural, interface, behavioral, repair or objective obligation is violated")
        claimed = certificate.get("verification", {})
        if 'refinement' in claimed:
            for field in ('status', 'method', 'initial_model_digest', 'final_model_digest', 'refinement_count',
                          'assumptions', 'final_catalog_membership_required'):
                if claimed['refinement'].get(field) != refinement.get(field):
                    fail('Reported refinement verification is false: ' + field)
        for layer in ("structural", "interface", "semantic", "target", "realized_repairs"):
            if layer in claimed and claimed[layer].get("status") != verification[layer]["status"]:
                fail("Reported verification status is false: " + layer)
        if errors: status = "REJECTED"
        elif not spec_bound: status = "UNBOUND_SPECIFICATION"
        elif (any(r.status == "UNKNOWN" for r in checked) or provenance["status"] == "UNKNOWN" or graph.unresolved_dependencies
              or (decoding["required"] and decoding["status"] == "UNKNOWN")):
            status = "PARTIAL_UNKNOWN"
        elif region_check["status"] == "FEASIBLE": status = "FEASIBLE_VERIFIED"
        elif any(r.status == "TESTED" for r in checked) or refinement['status'] == 'TESTED': status = "VERIFIED_TESTED"
        else: status = "CERTIFIED_MODEL_RELATIVE"
        if "final_certification_status" in certificate and certificate["final_certification_status"] != status:
            fail("Reported final certification status is false")
            status = "REJECTED"
        return {"valid": not errors and spec_bound, "accepted": status in {"CERTIFIED_MODEL_RELATIVE", "VERIFIED_TESTED", "FEASIBLE_VERIFIED"},
                "status": status, "errors": errors, "warnings": warnings, "verification": verification,
                "scope": "Only the externally declared finite permission model and named observations; no global semantic minimality or arbitrary-program non-interference claim."}
    except Exception as exc:
        errors.append(type(exc).__name__ + ": " + str(exc))
        return {"valid": False, "accepted": False, "status": "REJECTED", "errors": errors,
                "warnings": warnings, "verification": verification}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--edited", type=Path, required=True)
    parser.add_argument("--instruction", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True, help="Normative specification supplied independently from the certificate")
    parser.add_argument("--oracle-python")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    def read_exact(path):
        with path.open(encoding="utf-8", newline="") as stream:
            return stream.read()
    report = verify_edit_certificate(json.loads(args.certificate.read_text()), read_exact(args.original),
                                     read_exact(args.edited), read_exact(args.instruction),
                                     expected_spec=json.loads(args.spec.read_text()), oracle_python=args.oracle_python)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(text)
    print(text, end="")
    raise SystemExit(0 if report["accepted"] else 1)


if __name__ == "__main__":
    main()
