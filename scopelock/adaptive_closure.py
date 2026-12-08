"""Finite-budget counterexample-guided refinement of declared repair permissions.

Generation failures and individual semantic counterexamples trigger retries in
place. Scope expands only after a separate necessity checker validates a new
obligation. The included catalog checker proves necessity only relative to a
fixed, explicitly exhaustive finite repair catalog, never all possible programs.
"""
from __future__ import annotations
import hashlib
import itertools
from dataclasses import asdict, dataclass, replace
from .counterexamples import Counterexample, ValidationOutcome
from .dependency_constraints import (FiniteRepairModel, MandatoryObligation, RepairObligation,
                                      canonical_json, digest, feasibility_violations)
from .region_optimizer import optimize_region, verify_region_certificate

@dataclass(frozen=True)
class AdaptiveResult:
    status: str
    candidate: str | None
    region: tuple[str, ...]
    model: FiniteRepairModel
    optimization_certificate: dict
    validation: ValidationOutcome | None
    history: tuple[dict, ...]
    generation_attempts: int
    refinements: int
    abstention_reason: str | None

    @property
    def accepted(self):
        return self.status == 'VALIDATED'

    def to_dict(self):
        value = asdict(self)
        value['model'] = self.model.to_dict()
        value['validation'] = self.validation.to_dict() if self.validation else None
        value['accepted'] = self.accepted
        value['note'] = 'VALIDATED is not an independent end-to-end certificate; run the separate certificate verifier'
        return value


def _parsed_obligation(payload):
    if not isinstance(payload, dict) or set(payload) != {'kind', 'constraint'}:
        raise ValueError('Obligation must specify exactly kind and constraint')
    if payload['kind'] == 'mandatory': return MandatoryObligation.from_dict(payload['constraint'])
    if payload['kind'] == 'repair': return RepairObligation.from_dict(payload['constraint'])
    raise ValueError('Unknown obligation kind')


def _refine(model, obligation):
    previous = {o.id: o for o in model.mandatory + model.repairs}
    if obligation.id in previous:
        raise ValueError('Refinement cannot replace, weaken or repeat an existing obligation')
    if not obligation.active:
        raise ValueError('An inactive obligation is not a constraint refinement')
    if isinstance(obligation, MandatoryObligation):
        return replace(model, mandatory=model.mandatory + (obligation,))
    return replace(model, repairs=model.repairs + (obligation,))


def run_adaptive(model, generate, validate, *, objective='units', max_generations=4,
                 max_refinements=2, check_scope_obligation=None, enumeration_limit=20):
    """generate(region, attempt, history)->str; validate(candidate, region)->outcome.

    check_scope_obligation(cex,model)->dict must return valid=True plus an explicit
    finite-model scope, checker identifier and recheckable evidence. Its code and
    trusted catalog/contracts are part of the verification assumptions. An
    unchecked cex field named 'proven' is never accepted by this controller.
    Termination assumes each optimizer/generator/validator/checker invocation
    returns; external GPU/execution runners must enforce their own timeouts.
    """
    if type(max_generations) is not int or max_generations < 1 or type(max_refinements) is not int or max_refinements < 0:
        raise ValueError('Budgets must be finite nonnegative integers, with at least one generation')
    if isinstance(model, dict): model = FiniteRepairModel.from_dict(model)
    history, seen, seen_candidate_regions, refinements = [], set(), set(), 0
    candidate, validation, region, certificate = None, None, (), {}
    def finish(status, attempts, reason):
        return AdaptiveResult(status, candidate, region, model, certificate, validation,
                              tuple(history), attempts, refinements, reason)
    for attempt in range(1, max_generations + 1):
        optimum = optimize_region(model, objective, enumeration_limit=enumeration_limit)
        region, certificate = optimum.region, optimum.certificate
        checked = verify_region_certificate(model, certificate)
        if not optimum.feasible or not checked.get('valid'):
            history.append({'event': 'optimization_failed', 'result': optimum.to_dict(), 'independent_check': checked})
            return finish('ABSTAINED', attempt - 1, 'No independently verified feasible region')
        history.append({'event': 'generation', 'attempt': attempt, 'model_digest': model.model_digest,
                        'region': list(region), 'minimality_status': optimum.status})
        try:
            candidate = generate(region, attempt, tuple(history))
            if not isinstance(candidate, str): raise TypeError('Generator must return source text')
        except Exception as exc:
            history.append({'event': 'generation_error', 'attempt': attempt, 'type': type(exc).__name__, 'error': str(exc)})
            continue
        candidate_digest = hashlib.sha256(candidate.encode()).hexdigest()
        key = model.model_digest, candidate_digest
        if key in seen:
            history.append({'event': 'repeated_candidate', 'model_digest': key[0], 'candidate_digest': key[1]})
            return finish('ABSTAINED', attempt, 'Repeated candidate under an unchanged finite model')
        seen.add(key)
        permission_state = tuple(region), candidate_digest
        if permission_state in seen_candidate_regions:
            history.append({'event': 'candidate_permission_cycle', 'region': list(region),
                            'candidate_digest': candidate_digest, 'model_digest': model.model_digest})
            return finish('ABSTAINED', attempt, 'Candidate/permission cycle after constraint refinement')
        seen_candidate_regions.add(permission_state)
        try:
            validation = validate(candidate, region)
            if not isinstance(validation, ValidationOutcome): raise TypeError('Validator must return ValidationOutcome')
        except Exception as exc:
            history.append({'event': 'validation_error', 'attempt': attempt, 'type': type(exc).__name__, 'error': str(exc)})
            continue
        history.append({'event': 'validation', 'attempt': attempt, 'candidate_digest': candidate_digest,
                        'outcome': validation.to_dict()})
        if validation.accepted:
            return finish('VALIDATED', attempt, None)
        expanded = False
        for cex in validation.counterexamples:
            event = {'event': 'scope_decision', 'counterexample': cex.to_dict(), 'decision': 'retry_same_region'}
            if cex.scope_necessity != 'proven_model_obligation' or not cex.obligation or check_scope_obligation is None:
                event['reason'] = 'A candidate-specific failure or unchecked claim does not establish necessary scope expansion'
            elif refinements >= max_refinements:
                event['reason'] = 'Finite refinement budget exhausted'
            else:
                try:
                    proof = check_scope_obligation(cex, model)
                    event['proof_check'] = proof
                    if not (isinstance(proof, dict) and proof.get('valid') is True and
                            proof.get('scope') == 'declared_finite_repair_model' and
                            isinstance(proof.get('checker'), str) and proof.get('evidence')):
                        raise ValueError('Necessity evidence was not verified in a declared finite model')
                    previous_digest = model.model_digest
                    refined = _refine(model, _parsed_obligation(cex.obligation))
                    event.update(decision='refine', reason='Independently checked finite-model obligation',
                                 previous_model_digest=previous_digest, next_model_digest=refined.model_digest,
                                 added_obligation=cex.obligation)
                    model = refined; refinements += 1; expanded = True
                except Exception as exc:
                    event['reason'] = str(exc)
            history.append(event)
            if expanded: break  # Re-optimize after each justified obligation.
    return finish('ABSTAINED', max_generations, 'Finite generation budget exhausted')


@dataclass(frozen=True)
class FiniteRepairCatalog:
    """Caller-declared finite search space, frozen independently of generation."""
    contract_id: str
    candidates: tuple[tuple[str, str], ...]  # identifier, artifact
    exhaustive_assumption: str

    def __post_init__(self):
        if not self.contract_id or not self.exhaustive_assumption or not self.candidates:
            raise ValueError('A nonempty catalog needs a contract and explicit finite-exhaustiveness assumption')
        ids = [identifier for identifier, _ in self.candidates]
        if len(set(ids)) != len(ids): raise ValueError('Duplicate catalog identifiers')

    @property
    def catalog_digest(self):
        return digest({'contract_id': self.contract_id, 'candidates': list(self.candidates),
                       'exhaustive_assumption': self.exhaustive_assumption})


def catalog_scope_checker(catalog, assess_candidate, enumeration_limit=16):
    """Return a separate exhaustive checker for a fixed finite repair catalog.

    assess_candidate(artifact) must independently return {'satisfies_contract':
    bool, 'required_units': [...]} from executable/formal contracts and actual
    source differences. It must not accept the generator's claimed outcome.
    The checker enumerates every model-feasible permission SUPERSET of each
    repair's actual changed units. Permissions can include unchanged mandatory
    seeds; confusing changes with permissions would produce unsound necessity.
    The catalog restriction is a declared assumption, not a proof that arbitrary
    program repairs have been enumerated. No satisfying repair => no certificate.
    Larger models are rejected rather than silently approximated.
    """
    def check(cex, model):
        evidence = {'catalog_digest': catalog.catalog_digest,
                    'assumption': catalog.exhaustive_assumption, 'assessments': []}
        response = {'valid': False, 'scope': 'declared_finite_repair_model',
                    'checker': 'exhaustive_finite_repair_catalog_v1', 'evidence': evidence}
        if type(enumeration_limit) is not int or not 0 <= enumeration_limit <= 20:
            raise ValueError('Catalog enumeration limit must be an integer from 0 to 20')
        if len(model.units) > enumeration_limit:
            response['error'] = 'Permission-superset enumeration exceeds declared limit'; return response
        if cex.contract_id != catalog.contract_id or cex.evidence.get('catalog_digest') != catalog.catalog_digest:
            response['error'] = 'Catalog/contract binding mismatch'; return response
        obligation = _parsed_obligation(cex.obligation)
        refined = _refine(model, obligation)
        feasible_repairs, permission_checks = 0, 0
        for identifier, artifact in catalog.candidates:
            assessment = assess_candidate(artifact)
            if type(assessment.get('satisfies_contract')) is not bool:
                raise ValueError('Catalog assessment must return a strict boolean')
            required = set(assessment.get('required_units', ()))
            if not required <= set(model.units): raise ValueError('Catalog assessment references unknown units')
            evidence['assessments'].append({'id': identifier, 'artifact_digest': hashlib.sha256(artifact.encode()).hexdigest(),
                                            'satisfies_contract': assessment['satisfies_contract'], 'required_units': sorted(required)})
            if not assessment['satisfies_contract']: continue
            free_units = tuple(sorted(set(model.units) - required))
            has_feasible_permission = False
            for bits in itertools.product((False, True), repeat=len(free_units)):
                region = required | {u for u, included in zip(free_units, bits) if included}
                if feasibility_violations(model, region): continue
                has_feasible_permission = True; permission_checks += 1
                if feasibility_violations(refined, region):
                    evidence['refuting_permission_region'] = sorted(region)
                    evidence['refuting_candidate_id'] = identifier
                    response['error'] = 'A valid finite-catalog repair refutes the proposed necessity'; return response
            if has_feasible_permission: feasible_repairs += 1
        evidence['satisfying_repair_count'] = feasible_repairs
        evidence['feasible_permission_supersets_checked'] = permission_checks
        response['valid'] = feasible_repairs > 0
        if not feasible_repairs: response['error'] = 'No valid finite-catalog repair; necessity would be vacuous'
        return response
    return check
