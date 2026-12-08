"""Training-free proof-carrying edit orchestration with explicit abstention.

The injected generator is the only model-facing component. It receives a region,
attempt number and feedback history, never a reference implementation. A result
is accepted only after the standalone certificate verifier reruns its checks.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

from .adaptive_closure import run_adaptive
from .certificates import create_edit_certificate, text_digest
from .dependency_constraints import FiniteRepairModel, digest
from .pdg import extract_pdg
from .region_optimizer import optimize_region
from .refinement_evidence import (authorized_catalogs, check_authorized_refinement,
                                  promote_catalog_counterexamples, replay_refinements)
from .verifier import candidate_validation_outcome, verify_edit_certificate


def _model_feedback(history):
    """Whitelist public retry feedback; never reveal held-out test values or SMT queries."""
    def cex_summary(value):
        return {key: value[key] for key in ('identifier', 'counterexample_id', 'category', 'contract_id',
                                            'affected_units', 'dependency_path', 'scope_necessity') if key in value}
    public = []
    for event in history:
        safe = {key: event[key] for key in ('event', 'attempt', 'region', 'model_digest', 'minimality_status',
                                           'candidate_digest', 'decision') if key in event}
        if event.get('event') == 'validation':
            outcome = event.get('outcome', {})
            safe['validation'] = {key: outcome[key] for key in ('accepted', 'structural_status', 'interface_status', 'semantic_status') if key in outcome}
            safe['validation']['counterexamples'] = [cex_summary(c) for c in outcome.get('counterexamples', ())]
        if 'counterexample' in event:
            safe['counterexample'] = cex_summary(event['counterexample'])
        public.append(safe)
    # Callbacks cannot mutate the controller's own nested history values.
    return tuple(json.loads(json.dumps(public)))


@dataclass
class ProofCarryingEditResult:
    status: str
    accepted: bool
    candidate: str | None
    certificate: dict | None
    verification: dict | None
    adaptive: dict | None
    attempts: list[dict]
    timings: dict
    abstention_reason: str | None = None

    def to_dict(self):
        return asdict(self)


def run_proof_carrying_edit(original, instruction, domain, expected_spec, generator, *,
                            max_generations=3, max_refinements=0, model_metadata=None,
                            oracle_python=None, check_scope_obligation=None,
                            decoding_metadata=None, enumeration_limit=20):
    """Run finite candidate retries and independently verify the returned edit.

    Normative ``expected_spec`` requires domain, objective, contracts, seeds and
    the frozen finite region model. Automatically authorizing a changed model by
    rewriting this specification is forbidden. Optional ``refinement_catalogs``
    authorize independently replayable finite-catalog refinement. Final accepted
    edits must belong to every catalog used; arbitrary-program necessity is not
    established. Unreplayable scope changes explicitly abstain.
    """
    started = time.perf_counter()
    timings, attempts = {}, []
    adaptive = None
    try:
        # Isolate the normative declaration from mutations by a callback.
        spec = json.loads(json.dumps(expected_spec, allow_nan=False))
        required = {'domain', 'objective', 'contracts', 'mandatory_seeds', 'region_model'}
        if not required <= set(spec):
            raise ValueError('Pipeline specification requires: ' + ', '.join(sorted(required)))
        if spec['domain'] != domain:
            raise ValueError('Domain differs from normative specification')
        if not callable(generator): raise TypeError('Generator must be callable')
        model = FiniteRepairModel.from_dict(spec['region_model'])
        graph = extract_pdg(original, domain, context=spec.get('graph_context', {}))
        if model.graph_digest != graph.digest() or set(model.units) != set(graph.units):
            raise ValueError('Normative model is not bound to the source-derived graph')
        if sorted(model.seeds) != sorted(spec['mandatory_seeds']):
            raise ValueError('Normative mandatory seeds do not match the finite model')
        catalogs = authorized_catalogs(spec)
        current_model = [model]
        initial_optimum = optimize_region(model, spec['objective'], enumeration_limit=enumeration_limit)
        if not initial_optimum.feasible:
            raise ValueError('Normative finite model has no verified feasible edit permission')
        def generate(region, attempt, history):
            candidate = generator(region, attempt, _model_feedback(history))
            if isinstance(candidate, str):
                attempts.append({'attempt': attempt, 'region': list(region), 'candidate': candidate,
                                 'candidate_sha256': text_digest(candidate)})
            return candidate
        def validate(candidate, region):
            optimum = optimize_region(current_model[0], spec['objective'], enumeration_limit=enumeration_limit)
            if tuple(region) != tuple(optimum.region):
                raise ValueError('Candidate region differs from the current independently optimized model')
            active_contract_ids = {i for c in optimum.certificate.get('selected_alternatives', [])
                                   for i in c.get('contract_ids', [])}
            active_contracts = [c for c in spec['contracts'] if c['role'] != 'repair' or c['id'] in active_contract_ids]
            decoding = spec.get('decoding_constraints')
            if decoding is not None and catalogs:
                if not set(region) <= set(decoding) <= set(graph.units):
                    raise ValueError('Normative decoding constraints do not cover current holes')
                decoding = {u: decoding[u] for u in region}
            outcome = candidate_validation_outcome(original, candidate, domain, region, active_contracts,
                                                    graph_context=spec.get('graph_context', {}),
                                                    decoding_constraints=decoding, oracle_python=oracle_python)
            return promote_catalog_counterexamples(outcome, candidate, current_model[0], original=original,
                                                    domain=domain, spec=spec, oracle_python=oracle_python) if catalogs else outcome
        def checked_scope(cex, actual_model):
            from .adaptive_closure import _parsed_obligation, _refine
            if actual_model.model_digest != current_model[0].model_digest:
                raise ValueError('Adaptive model state differs from replay state')
            proof = check_authorized_refinement(cex, actual_model, original=original, domain=domain,
                                                spec=spec, oracle_python=oracle_python)
            if proof.get('valid'):
                current_model[0] = _refine(actual_model, _parsed_obligation(cex.obligation))
            return proof
        adaptive_start = time.perf_counter()
        adaptive = run_adaptive(model, generate, validate, objective=spec['objective'],
                                max_generations=max_generations, max_refinements=max_refinements,
                                check_scope_obligation=checked_scope if catalogs else check_scope_obligation,
                                enumeration_limit=enumeration_limit)
        timings['adaptive_seconds'] = time.perf_counter() - adaptive_start
        if not catalogs and (adaptive.model.model_digest != model.model_digest or adaptive.refinements):
            timings['total_seconds'] = time.perf_counter() - started
            return ProofCarryingEditResult('ABSTAINED_UNVERIFIED_REFINEMENT', False, adaptive.candidate,
                                           None, {'status': 'UNKNOWN', 'reason': 'Refinement necessity was not independently replayed against the frozen external specification'},
                                           adaptive.to_dict(), attempts, timings,
                                           'The original normative region model cannot be silently replaced by a generator-refined model.')
        if adaptive.candidate is None:
            timings['total_seconds'] = time.perf_counter() - started
            return ProofCarryingEditResult('ABSTAINED', False, None, None, None,
                                           adaptive.to_dict(), attempts, timings, adaptive.abstention_reason)
        if catalogs:
            replay_refinements(original, adaptive.candidate, domain, spec, adaptive.history, adaptive.model,
                               oracle_python=oracle_python)
        creation_start = time.perf_counter()
        certificate = create_edit_certificate(original, adaptive.candidate, instruction, domain,
                                               model.seeds, adaptive.region, adaptive.model, adaptive.optimization_certificate,
                                               spec['contracts'], history=list(adaptive.history),
                                               model_metadata=model_metadata, expected_spec=spec,
                                               decoding_metadata=decoding_metadata, oracle_python=oracle_python)
        timings['certificate_generation_seconds'] = time.perf_counter() - creation_start
        verification_start = time.perf_counter()
        report = verify_edit_certificate(certificate, original, adaptive.candidate, instruction,
                                         expected_spec=spec, oracle_python=oracle_python,
                                         enumeration_limit=enumeration_limit)
        timings['independent_verification_seconds'] = time.perf_counter() - verification_start
        timings['total_seconds'] = time.perf_counter() - started
        accepted = adaptive.accepted and report['accepted']
        return ProofCarryingEditResult(report['status'] if accepted else 'ABSTAINED', accepted,
                                       adaptive.candidate, certificate, report, adaptive.to_dict(), attempts, timings,
                                       None if accepted else adaptive.abstention_reason or 'Independent final certificate check did not accept the candidate.')
    except Exception as exc:
        timings['total_seconds'] = time.perf_counter() - started
        return ProofCarryingEditResult('ABSTAINED', False, adaptive.candidate if adaptive else None,
                                       None, {'valid': False, 'accepted': False, 'status': 'REJECTED',
                                              'errors': [type(exc).__name__ + ': ' + str(exc)]},
                                       adaptive.to_dict() if adaptive else None, attempts, timings,
                                       type(exc).__name__ + ': ' + str(exc))
