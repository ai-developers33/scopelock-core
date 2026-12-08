"""Create proof-carrying edits; the verifier always recomputes claimed results."""
from __future__ import annotations

import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version

from .dependency_constraints import FiniteRepairModel, digest
from .pdg import extract_pdg


def text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def implementation_versions():
    packages = {}
    for name in ("z3-solver", "python-hcl2", "xgrammar", "transformers", "torch"):
        try: packages[name] = version(name)
        except PackageNotFoundError: packages[name] = None
    return {"python_ast": platform.python_version(), "packages": packages}


def protected_spans(source, graph, region):
    intervals = sorted((graph.units[u].start_char, graph.units[u].end_char, u) for u in region)
    spans, cursor = [], 0
    for start, end, _ in intervals:
        if not cursor <= start < end <= len(source):
            raise ValueError("Overlapping or invalid editable intervals")
        text = source[cursor:start]
        spans.append({"start_char": cursor, "end_char": start,
                      "start_byte": len(source[:cursor].encode()), "end_byte": len(source[:start].encode()),
                      "sha256": text_digest(text)})
        cursor = end
    spans.append({"start_char": cursor, "end_char": len(source),
                  "start_byte": len(source[:cursor].encode()), "end_byte": len(source.encode()),
                  "sha256": text_digest(source[cursor:])})
    return spans


def create_edit_certificate(original: str, edited: str, instruction: str, domain: str,
                            seeds, region, region_model, region_certificate: dict,
                            contracts: list[dict], history=None, model_metadata=None,
                            expected_spec=None, decoding_metadata=None, unit_replacements=None,
                            oracle_python=None) -> dict:
    """Record evidence, then invoke the independent checker to label the outcome.

    ``expected_spec`` is the normative external specification. Embedding a copy in
    a certificate does not make it authoritative; verification must receive it
    independently. Stable structural unit identities are required in this version.
    """
    model = FiniteRepairModel.from_dict(region_model) if isinstance(region_model, dict) else region_model
    context = (expected_spec or {}).get("graph_context", {})
    graph = extract_pdg(original, domain, context=context)
    candidate = extract_pdg(edited, domain, context=context)
    selected = sorted(set(region))
    if not set(selected) <= set(graph.units):
        raise ValueError("Unknown authorized edit unit")
    if unit_replacements is None:
        missing = set(selected) - set(candidate.units)
        if missing:
            raise ValueError("Renamed/removed units need a future explicit correspondence model")
        unit_replacements = {u: candidate.units[u].source_text for u in selected}
    spec = expected_spec or {"contracts": contracts, "mandatory_seeds": sorted(set(seeds)),
                             "region_model": model.to_dict(), "graph_context": context,
                             "dependency_conditions": {}}
    used_catalogs = {event.get('counterexample', {}).get('evidence', {}).get('catalog_id')
                    for event in (history or []) if event.get('decision') == 'refine'}
    catalog_assumptions = [item['exhaustive_assumption'] for item in spec.get('refinement_catalogs', [])
                           if item['id'] in used_catalogs]
    certificate = {
        "schema": "scopelock.edit-certificate.v2", "domain": domain,
        "original_artifact_sha256": text_digest(original), "edited_artifact_sha256": text_digest(edited),
        "edit_instruction_sha256": text_digest(instruction), "specification_sha256": digest(spec),
        "dependency_graph_sha256": graph.digest(), "dependency_graph": graph.to_dict(),
        "graph_context": context, "mandatory_seeds": sorted(set(seeds)),
        "authorized_editable_region": selected, "protected_source_spans": protected_spans(original, graph, selected),
        "unit_replacements": dict(unit_replacements), "region_model": model.to_dict(),
        "minimum_cost_evidence": region_certificate,
        "activated_dependency_constraints": region_certificate.get("activated_obligations", []),
        "counterexample_refinement_history": history or [],
        "actual_changed_units": sorted(u for u in selected if unit_replacements.get(u) != graph.units[u].source_text),
        "contracts": contracts, "contracts_sha256": digest(contracts),
        "verification_assumptions": list(graph.assumptions) + list(model.assumptions) + catalog_assumptions,
        "versions": implementation_versions(), "model_and_tokenizer": model_metadata or {},
        "decoding": decoding_metadata or {},
        "history_evidence_scope": "Logical finite-catalog refinement is independently replayed when externally authorized. Generation and masking history remain unauthenticated telemetry.",
    }
    from .verifier import verify_edit_certificate
    report = verify_edit_certificate(certificate, original, edited, instruction,
                                     expected_spec=expected_spec, oracle_python=oracle_python)
    certificate["verification"] = report["verification"]
    certificate["final_certification_status"] = report["status"]
    return certificate
