"""Independent replay for externally authorized, explicitly finite repair catalogs.

The finite catalog is normative input, never inferred from failed generations.
Necessity holds only within that catalog and its declared observation predicate;
accepted final edits must belong to every catalog used in a refinement. A catalog
is not evidence that arbitrary source programs have been exhaustively searched.
"""
from __future__ import annotations

from dataclasses import replace

from .adaptive_closure import (FiniteRepairCatalog, _parsed_obligation, _refine,
                               catalog_scope_checker)
from .certificates import text_digest
from .counterexamples import Counterexample
from .dependency_constraints import FiniteRepairModel, digest
from .pdg import extract_pdg
from .region_optimizer import optimize_region
from .semantic_contracts import verify_contracts


def authorized_catalogs(spec):
    """Parse a small external declaration, rejecting unsupported authority fields."""
    declarations = spec.get('refinement_catalogs', [])
    if not isinstance(declarations, list) or len(declarations) > 16:
        raise ValueError('At most 16 explicit refinement catalogs are supported')
    contracts = {c['id']: c for c in spec['contracts']}
    result = {}
    for item in declarations:
        fields = {'id', 'contract_id', 'exhaustive_assumption', 'candidates', 'obligation', 'enumeration_limit'}
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError('A refinement catalog must contain exactly its declared schema fields')
        name = item['id']
        if not isinstance(name, str) or not name or name in result:
            raise ValueError('Refinement catalog IDs must be distinct nonempty strings')
        if item['contract_id'] not in contracts or contracts[item['contract_id']]['role'] not in {'target', 'preservation'}:
            raise ValueError('Catalog must bind an external target or preservation contract')
        limit = item['enumeration_limit']
        if type(limit) is not int or not 0 <= limit <= 16:
            raise ValueError('Catalog permission enumeration limit must be an integer from 0 to 16')
        rows = item['candidates']
        if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
            raise ValueError('A catalog must contain 1 to 32 explicit candidate artifacts')
        if any(not isinstance(r, dict) or set(r) != {'id', 'artifact'} or
               not isinstance(r['id'], str) or not r['id'] or not isinstance(r['artifact'], str) or
               len(r['artifact'].encode()) > 512000 for r in rows):
            raise ValueError('Malformed or oversized finite catalog artifact')
        if not isinstance(item['exhaustive_assumption'], str):
            raise ValueError('Catalog exhaustiveness must be an explicit text assumption')
        _parsed_obligation(item['obligation'])
        catalog = FiniteRepairCatalog(item['contract_id'], tuple((r['id'], r['artifact']) for r in rows),
                                      item['exhaustive_assumption'])
        result[name] = (item, catalog, contracts[item['contract_id']])
    return result


def _artifact_assessment(original, artifact, domain, spec, contract, oracle_python=None):
    """Recompute source changes and the bound predicate; UNKNOWN is not false."""
    from .verifier import _interfaces, _structural
    from .certificates import protected_spans
    if domain == 'python':
        compile(artifact, '<finite-catalog-artifact>', 'exec')
    graph = extract_pdg(original, domain, context=spec.get('graph_context', {}))
    candidate = extract_pdg(artifact, domain, context=spec.get('graph_context', {}))
    if graph.unresolved_dependencies or candidate.unresolved_dependencies:
        raise ValueError('Unknown catalog dependency/effect cannot establish repair necessity')
    if set(candidate.units) != set(graph.units):
        raise ValueError('Catalog requires stable source-unit identities')
    required = {u for u in graph.units if candidate.units[u].source_text != graph.units[u].source_text}
    metadata = {'unit_replacements': {u: candidate.units[u].source_text for u in required},
                'protected_source_spans': protected_spans(original, graph, required),
                'actual_changed_units': sorted(required)}
    structural = _structural(original, artifact, graph, candidate, required, metadata)
    interfaces = _interfaces(original, artifact, graph, candidate, required)
    if structural.status != 'PROVED' or interfaces.status != 'PROVED':
        # This conservative implementation requires complete compatibility even
        # for catalog artifacts that fail the observation predicate.
        raise ValueError('Catalog artifact has unsupported structure or interfaces')
    result = verify_contracts(original, artifact, domain, [contract], oracle_python=oracle_python)[0]
    if result.status == 'UNKNOWN':
        raise ValueError('An UNKNOWN catalog contract cannot be excluded as an invalid repair')
    return {'satisfies_contract': result.status in {'PROVED', 'TESTED'},
            'required_units': sorted(required), 'contract_result': result.to_dict()}


def check_authorized_refinement(cex, model, *, original, domain, spec, oracle_python=None):
    """Recompute both failed-candidate evidence and finite-model necessity."""
    catalogs = authorized_catalogs(spec)
    name = cex.evidence.get('catalog_id')
    if name not in catalogs:
        raise ValueError('Refinement refers to an unauthorized finite catalog')
    item, catalog, contract = catalogs[name]
    if cex.scope_necessity != 'proven_model_obligation' or cex.contract_id != catalog.contract_id:
        raise ValueError('Refinement contract/scope binding mismatch')
    if cex.obligation != item['obligation'] or cex.evidence.get('catalog_digest') != catalog.catalog_digest:
        raise ValueError('Refinement obligation or catalog differs from external authority')
    failing = cex.evidence.get('failing_candidate')
    if not isinstance(failing, str) or len(failing.encode()) > 512000 or cex.evidence.get('failing_candidate_sha256') != text_digest(failing):
        raise ValueError('Failed candidate is missing or its digest is wrong')
    optimum = optimize_region(model, spec['objective'], enumeration_limit=item['enumeration_limit'])
    if not optimum.feasible or optimum.status != 'CERTIFIED_OPTIMAL':
        raise ValueError('Refinement requires an independently enumerable initial optimum')
    failed = _artifact_assessment(original, failing, domain, spec, contract, oracle_python)
    if failed['contract_result']['status'] != 'VIOLATED' or not set(failed['required_units']) <= set(optimum.region):
        raise ValueError('Refinement trigger is not a verified contract failure within the current region')
    actual_cex = failed['contract_result']['counterexamples']
    if not any(c.get('counterexample_id') == cex.identifier and c.get('category') == cex.category for c in actual_cex):
        raise ValueError('Counterexample identifier/category differs from recomputed contract failure')
    assessments = {}
    def assess(artifact):
        record = _artifact_assessment(original, artifact, domain, spec, contract, oracle_python)
        assessments[text_digest(artifact)] = record
        return record
    proof = catalog_scope_checker(catalog, assess, enumeration_limit=item['enumeration_limit'])(cex, model)
    proof['evidence']['catalog_id'] = name
    proof['evidence']['failed_candidate_sha256'] = text_digest(failing)
    proof['evidence']['contract_assessments'] = assessments
    proof['evidence']['predicate_status'] = 'TESTED' if any(
        r['contract_result']['status'] == 'TESTED' for r in assessments.values()) else 'PROVED'
    return proof


def promote_catalog_counterexamples(outcome, candidate, model, *, original, domain, spec, oracle_python=None):
    """Only promote an observed violation after the separate exhaustive checker."""
    if outcome.accepted:
        return outcome
    catalogs = authorized_catalogs(spec)
    used_ids = {o.id for o in model.mandatory + model.repairs}
    examples = []
    for cex in outcome.counterexamples:
        promoted = cex
        for name, (item, catalog, _) in catalogs.items():
            if cex.contract_id != catalog.contract_id or _parsed_obligation(item['obligation']).id in used_ids:
                continue
            proposed = replace(cex, scope_necessity='proven_model_obligation', obligation=item['obligation'],
                               evidence={'catalog_id': name, 'catalog_digest': catalog.catalog_digest,
                                         'failing_candidate': candidate, 'failing_candidate_sha256': text_digest(candidate)})
            try:
                proof = check_authorized_refinement(proposed, model, original=original, domain=domain,
                                                     spec=spec, oracle_python=oracle_python)
                if proof['valid']:
                    promoted = proposed
                    break
            except (ValueError, SyntaxError, KeyError, TypeError):
                # Unsupported or refuted evidence leaves a candidate-specific
                # retry; it cannot acquire new permissions through an exception.
                continue
        examples.append(promoted)
    return replace(outcome, counterexamples=tuple(examples))


def replay_refinements(original, edited, domain, spec, history, final_model, oracle_python=None):
    """Validate a monotone model chain from original normative authority.

    This authenticates the logical derivation, not historical claims that a
    particular model generated a particular string at a particular time.
    """
    catalogs = authorized_catalogs(spec)
    initial = FiniteRepairModel.from_dict(spec['region_model'])
    current = initial
    checked, used = [], set()
    if not isinstance(history, (list, tuple)):
        raise ValueError('Refinement history must be a sequence')
    for event in history:
        if not isinstance(event, dict):
            raise ValueError('Malformed refinement history event')
        if event.get('event') != 'scope_decision' or event.get('decision') != 'refine':
            continue
        cex = Counterexample.from_dict(event['counterexample'])
        name = cex.evidence.get('catalog_id')
        if name in used:
            raise ValueError('A catalog cannot authorize repeated constraint refinement')
        if event.get('previous_model_digest') != current.model_digest or event.get('added_obligation') != cex.obligation:
            raise ValueError('Refinement model chain or added obligation was changed')
        proof = check_authorized_refinement(cex, current, original=original, domain=domain,
                                             spec=spec, oracle_python=oracle_python)
        if not proof['valid']:
            raise ValueError('Finite catalog refutes refinement necessity')
        # Compare deterministic semantic evidence, not solver wall-clock times.
        claimed = event.get('proof_check', {})
        for field in ('valid', 'scope', 'checker'):
            if claimed.get(field) != proof.get(field):
                raise ValueError('Recorded refinement proof disagrees with independent replay')
        for field in ('catalog_digest', 'catalog_id', 'failed_candidate_sha256', 'assessments',
                      'satisfying_repair_count', 'feasible_permission_supersets_checked', 'predicate_status', 'assumption'):
            if claimed.get('evidence', {}).get(field) != proof['evidence'].get(field):
                raise ValueError('Recorded refinement evidence was changed: ' + field)
        claimed_assessments = claimed.get('evidence', {}).get('contract_assessments', {})
        actual_assessments = proof['evidence']['contract_assessments']
        if set(claimed_assessments) != set(actual_assessments):
            raise ValueError('Recorded catalog contract assessments are incomplete')
        for key, assessment in actual_assessments.items():
            prior = claimed_assessments[key]
            if any(prior.get(field) != assessment[field] for field in ('satisfies_contract', 'required_units')) or \
                    prior.get('contract_result', {}).get('status') != assessment['contract_result']['status']:
                raise ValueError('Recorded catalog predicate or source-difference evidence was changed')
        current = _refine(current, _parsed_obligation(cex.obligation))
        if event.get('next_model_digest') != current.model_digest:
            raise ValueError('Refinement next-model digest mismatch')
        if edited not in {artifact for _, artifact in catalogs[name][1].candidates}:
            raise ValueError('Final edit is outside the finite catalog that justified scope refinement')
        checked.append({'catalog_id': name, 'proof': proof, 'next_model_digest': current.model_digest})
        used.add(name)
    if current.model_digest != final_model.model_digest:
        raise ValueError('Final region model is not the replayed monotone refinement of external authority')
    return {'status': 'TESTED' if any(c['proof']['evidence']['predicate_status'] == 'TESTED' for c in checked) else 'PROVED',
            'method': 'independent_finite_catalog_refinement_replay',
            'initial_model_digest': initial.model_digest, 'final_model_digest': current.model_digest,
            'refinement_count': len(checked), 'checks': checked,
            'assumptions': [catalogs[name][1].exhaustive_assumption for name in sorted(used)],
            'scope': 'Only externally declared finite artifact catalogs and all feasible permission supersets; no universal source-program repair necessity.',
            'final_catalog_membership_required': bool(checked)}
