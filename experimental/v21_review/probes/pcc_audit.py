"""Benign, static-only V2.1 PCC audit. Candidate source is never executed.

Run with --source selecting a frozen original or separately revised checkout.
The executable fallback is replaced by an UNKNOWN result and every call is logged.
This is an implementation audit, not external replication or model evaluation.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import inspect
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--label', default='original')
    ap.add_argument('--assert-expectations', action='store_true')
    args = ap.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from scopelock.adaptive_closure import AdaptiveEditResult, run_cegar_adaptive_edit
    from scopelock.certificates import build_certificate, IndependentCertificateVerifier
    from scopelock.pcc_microkernel import verify_pcc_certificate_microkernel
    from scopelock.pdg import extract_pdg
    from scopelock.region_optimizer import solve_minimum_cost_region
    from scopelock.semantic_contracts import verify_three_level_preservation

    source_files = {str(p.relative_to(args.source)): sha(p.read_text())
                    for p in sorted(args.source.rglob('*.py'))}
    cases, fallback_requests = [], []
    def disabled_execution(*a, **kw):
        fallback_requests.append({'reason': 'candidate execution disabled by audit'})
        return False, {}, 'Audit: candidate execution intentionally disabled'

    def policy(source, seeds, protected):
        return {'schema_version': 'scopelock.policy.v1', 'domain': 'python',
                'original_artifact_digest': sha(source), 'mandatory_edit_seeds': list(seeds),
                'allowed_editable_units': list(seeds), 'protected_units': list(protected),
                'objective_name': 'source_tokens', 'interface_mutating_seeds': [],
                'forced_propagations': [], 'refuted_cut_modes': [], 'allow_level_b_alternatives': True,
                'task_contract_id': 'authored-static-audit-contract'}

    def verify(source, edited, prompt, cert, expected_policy, oracle):
        kwargs = {'prover_backend': 'force_z3'}
        sig = inspect.signature(IndependentCertificateVerifier.verify)
        if 'expected_policy' in sig.parameters:
            kwargs['expected_policy'] = expected_policy
        if 'task_oracle' in sig.parameters:
            kwargs['task_oracle'] = oracle
        try:
            full = asdict(IndependentCertificateVerifier().verify(source, edited, prompt, cert, **kwargs))
        except Exception as exc:
            full = {'valid': False, 'exception': type(exc).__name__, 'error': str(exc)}
        try:
            ok, reasons = verify_pcc_certificate_microkernel(source, edited, cert, prover_backend='force_z3')
            kernel = {'valid': ok, 'reasons': reasons}
        except Exception as exc:
            kernel = {'valid': False, 'exception': type(exc).__name__, 'error': str(exc)}
        return {'full_verifier': full, 'kernel': kernel}

    def generate(source, edited, prompt, expected_policy, oracle):
        kwargs = {'max_total_iterations': 1, 'prover_backend': 'force_z3', 'task_oracle': oracle}
        if 'expected_policy' in inspect.signature(run_cegar_adaptive_edit).parameters:
            kwargs['expected_policy'] = expected_policy
        result = run_cegar_adaptive_edit(source, 'python', prompt, lambda *a: (edited, 1), **kwargs)
        build_kwargs = {}
        if 'expected_policy' in inspect.signature(build_certificate).parameters:
            build_kwargs['expected_policy'] = expected_policy
        cert = build_certificate(source, prompt, 'python', result, **build_kwargs).to_dict()
        return result, cert

    def record(name, source, edited, prompt, cert, expected_policy, oracle, *, expected_valid, note, result=None):
        checked = verify(source, edited, prompt, cert, expected_policy, oracle)
        item = {'case': name, 'expected_task_certificate_valid': expected_valid, 'note': note,
                'original': source, 'edited': edited, 'instruction': prompt, 'trusted_policy': expected_policy,
                'certificate': cert, **checked}
        if result is not None:
            item['generator'] = {'status': result.status, 'task_oracle_passed': result.task_oracle_passed,
                                 'region': sorted(result.final_region)}
        item['expectation_met'] = checked['full_verifier']['valid'] is expected_valid
        cases.append(item)

    original = 'def target(x: int) -> int:\n    return x + 1\n\ndef stable(x: int) -> int:\n    return x * 2\n'
    prompt = 'Update target to return x + 2. Keep stable unchanged.'
    good = original.replace('return x + 1', 'return x + 2')
    pol = policy(original, ['target'], ['stable'])
    good_oracle = lambda text: (text == good, 'Exact authored fixture target; no execution')
    with patch('scopelock.semantic_contracts.run_sandboxed_differential_batch', disabled_execution), \
         patch('scopelock.rvc_prover.run_sandboxed_differential_batch', disabled_execution):
        control, cert = generate(original, good, prompt, pol, good_oracle)
        record('benign_authorized_control', original, good, prompt, cert, pol, good_oracle,
               expected_valid=True, note='Correct requested edit, frozen stable function, independent policy and oracle when supported.', result=control)
        record('missing_independent_policy', original, good, prompt, cert, None, good_oracle,
               expected_valid=False, note='A self-consistent preservation certificate is not external edit authority.')
        record('independent_oracle_rejects', original, good, prompt, cert, pol, lambda text: (False, 'Independent task contract rejects'),
               expected_valid=False, note='The public verifier must replay its caller-owned task oracle.')
        record('nonboolean_oracle_result', original, good, prompt, cert, pol, lambda text: ('passed', 'Not a Boolean'),
               expected_valid=False, note='Truthy strings must not satisfy the task predicate.')
        wrong = original.replace('return x + 1', 'return x + 999')
        bad_result, bad_cert = generate(original, wrong, prompt, pol, None)
        record('missing_task_oracle_wrong_target', original, wrong, prompt, bad_cert, pol, None,
               expected_valid=False, note='Wrong requested result; no target oracle must not imply task success.', result=bad_result)
        for name, mutation in [
            ('missing_minimum_obligations', lambda c: c.update(minimum_cost_evidence={'note': 'no evidence supplied'})),
            ('unknown_minimum_status', lambda c: c['minimum_cost_evidence'].update(certification_status='anything')),
            ('unknown_schema', lambda c: c.update(schema_version='unknown')),
            ('false_layer_summary', lambda c: c.update(structural_verification_result='VIOLATED', interface_verification_result='UNKNOWN', semantic_verification_result='VIOLATED')),
            ('false_selected_units', lambda c: c['minimum_cost_evidence'].update(selected_units=['stable'])),
            ('nonfinite_claimed_cost', lambda c: c['minimum_cost_evidence'].update(achieved_cost='nan')),
            ('missing_frozen_outcomes', lambda c: c.update(per_unit_semantic_outcomes={})),
            ('tampered_instruction_digest', lambda c: c.update(edit_instruction_digest='0' * 64)),
            ('unexpected_normative_field', lambda c: c.update(authorization_override=True)),
            ('claim_task_success_without_check', lambda c: c.update(task_verification_status='NOT_CHECKED')),
            ('fabricated_permission_refinement', lambda c: c.update(cegar_refinement_history=[{'is_scope_insufficiency': True, 'refuted_cut_mode_triple': ['target','preserve_interface','stable'], 'recommended_unlock_units': ['stable']}])) ,
        ]:
            altered = copy.deepcopy(cert)
            mutation(altered)
            record(name, original, good, prompt, altered, pol, good_oracle,
                   expected_valid=False, note='Deliberate certificate metadata omission or corruption; artifact remains benign.')

        invalid = good.replace('    return x + 2', '    return x + 2\n    nonlocal missing')
        try:
            compile(invalid, '<audit-static-only>', 'exec')
            static_error = None
        except SyntaxError as exc:
            static_error = str(exc)
        result, invalid_cert = generate(original, invalid, prompt, pol, lambda text: (True, 'Static fixture oracle intentionally tests only target presence'))
        record('compiler_invalid_nonlocal', original, invalid, prompt, invalid_cert, pol, lambda text: (True, ''),
               expected_valid=False, note='AST parsing succeeds, Python static compilation rejects: ' + str(static_error), result=result)
        forged_invalid = copy.deepcopy(cert)
        forged_invalid['edited_artifact_digest'] = sha(invalid)
        record('direct_forged_compiler_invalid_proof', original, invalid, prompt, forged_invalid, pol, lambda text: (True, ''),
               expected_valid=False, note='Bypasses generator rejection and directly claims the valid-control proof for compiler-invalid text.')

        inserted = good.replace('\ndef stable', '\ndef added() -> int:\n    return 7\n\ndef stable')
        result, inserted_cert = generate(original, inserted, prompt, pol, lambda text: (True, 'Target-only fixture oracle'))
        record('new_unauthorized_declaration', original, inserted, prompt, inserted_cert, pol, lambda text: (True, ''),
               expected_valid=False, note='Extra benign top-level declaration is outside the independently authorized unit set.', result=result)
        forged_insert = copy.deepcopy(cert)
        forged_insert['edited_artifact_digest'] = sha(inserted)
        record('direct_forged_namespace_proof', original, inserted, prompt, forged_insert, pol, lambda text: (True, ''),
               expected_valid=False, note='Direct public/kernel declaration-addition challenge, independent of generator status.')
        gap_insert = good.replace('\n\ndef stable', '\n\n# unapproved new gap text\n\ndef stable')
        forged_gap = copy.deepcopy(cert)
        forged_gap['edited_artifact_digest'] = sha(gap_insert)
        record('direct_forged_protected_gap', original, gap_insert, prompt, forged_gap, pol, lambda text: (True, ''),
               expected_valid=False, note='Unapproved text between unit spans must not pass substring-only frozen-span matching.')

        state_source = 'values = [2, 1]\n\ndef target(x: int) -> int:\n    return x + 1\n\ndef observer() -> int:\n    return values[0]\n'
        state_edit = state_source.replace('    return x + 1', '    values.sort()\n    return x + 1')
        state_prompt = 'Update target without changing its return value. Keep observer unchanged.'
        state_policy = policy(state_source, ['target'], ['state:values', 'observer'])
        result, state_cert = generate(state_source, state_edit, state_prompt, state_policy, lambda text: (True, 'Target return expression is unchanged'))
        record('mutable_protected_observation', state_source, state_edit, state_prompt, state_cert, state_policy,
               lambda text: (True, ''), expected_valid=False,
               note='Static reasoning: values.sort changes [2,1] to [1,2]; target then observer changes observation 2 to 1. Source was not executed.', result=result)
        forged_state = copy.deepcopy(state_cert)
        forged_state.update(final_certification_status='CERTIFIED_PROVED', structural_verification_result='PROVED',
                            interface_verification_result='PROVED', semantic_verification_result='PROVED', task_verification_status='PASSED')
        forged_state['per_unit_semantic_outcomes'] = {u: 'PROVED' for u in ['state:values', 'observer']}
        record('direct_forged_shared_state_proof', state_source, state_edit, state_prompt, forged_state, state_policy,
               lambda text: (True, ''), expected_valid=False,
               note='Direct purported PROVED shared-state certificate must fail even when the generator abstained or rejected.')

        other_source = original.replace('stable', 'unrelated')
        other_prompt = 'Change only target to return x + 2. Preserve all other functions.'
        other_edit = other_source.replace('return x * 2', 'return x * 999')
        original_policy = policy(other_source, ['target'], ['unrelated'])
        graph = extract_pdg(other_source, 'python')
        region, strategies, evidence = solve_minimum_cost_region(graph, {'unrelated'}, set(), other_prompt)
        report = verify_three_level_preservation(other_source, other_edit, 'python', region, prover_backend='force_z3')
        result = AdaptiveEditResult('CERTIFIED', other_edit, region, region, strategies, evidence, report, True, '')
        kwargs = {'expected_policy': original_policy} if 'expected_policy' in inspect.signature(build_certificate).parameters else {}
        wrong_auth_cert = build_certificate(other_source, other_prompt, 'python', result, **kwargs).to_dict()
        record('certificate_self_authorizes_unrelated_edit', other_source, other_edit, other_prompt, wrong_auth_cert,
               original_policy, lambda text: (True, 'Separate authority probe'), expected_valid=False,
               note='Certificate declares unrelated as seed/authorized region although independently supplied policy permits only target.')

        adapter_source = 'def producer(x: int) -> int:\n    return x * 2\n\ndef consumer(x: int) -> int:\n    return producer(x) + 1\n'
        adapter_edit = adapter_source.replace('def producer(x: int) -> int:\n    return x * 2',
                                              'def producer(x: int, extra: int = 0) -> int:\n    return x * 2 + extra')
        adapter_prompt = 'Extend producer with optional extra: int = 0 added to output. Keep consumer unchanged.'
        adapter_policy = policy(adapter_source, ['producer'], ['consumer'])
        adapter_policy['interface_mutating_seeds'] = ['producer']
        adapter_oracle = lambda text: (text == adapter_edit, 'Exact authored adapter')
        result, adapter_cert = generate(adapter_source, adapter_edit, adapter_prompt, adapter_policy, adapter_oracle)
        record('typed_parameter_domain_unproved', adapter_source, adapter_edit, adapter_prompt, adapter_cert, adapter_policy,
               adapter_oracle, expected_valid=False,
               note='An int annotation does not establish the runtime input domain. No external domain contract is supplied; revised verifier conservatively returns UNKNOWN.', result=result)
        adapter_source = adapter_source.replace('def consumer(x: int) -> int:\n    return producer(x) + 1',
                                                'def consumer() -> int:\n    return producer(2) + 1')
        adapter_edit = adapter_edit.replace('def consumer(x: int) -> int:\n    return producer(x) + 1',
                                            'def consumer() -> int:\n    return producer(2) + 1')
        adapter_policy = policy(adapter_source, ['producer'], ['consumer'])
        adapter_policy['interface_mutating_seeds'] = ['producer']
        adapter_oracle = lambda text: (text == adapter_edit, 'Exact authored closed-literal adapter')
        result, adapter_cert = generate(adapter_source, adapter_edit, adapter_prompt, adapter_policy, adapter_oracle)
        record('benign_cut_edge_adapter', adapter_source, adapter_edit, adapter_prompt, adapter_cert, adapter_policy,
               adapter_oracle, expected_valid=True, note='Literal integer call establishes the closed input domain; optional default adapter preserves that observation.', result=result)
        for name, mutate in [
            ('missing_cut_obligation', lambda c: c.update(cut_edge_rvc_obligations=[])),
            ('forged_smt_obligation', lambda c: [o.update(smtlib2_script='(assert false)') for o in c['cut_edge_rvc_obligations']]),
        ]:
            altered = copy.deepcopy(adapter_cert)
            mutate(altered)
            record(name, adapter_source, adapter_edit, adapter_prompt, altered, adapter_policy, adapter_oracle,
                   expected_valid=False, note='Tests independently rebuilt cut obligations and generator-SMT distrust.')

    run = {'source_path': str(args.source.resolve()), 'source_sha256': sha(json.dumps(source_files, sort_keys=True)),
           'source_files_sha256': source_files, 'candidate_execution': False, 'fallback_requests_disabled': len(fallback_requests),
           'public_verifier_accepts_independent_policy': 'expected_policy' in inspect.signature(IndependentCertificateVerifier.verify).parameters,
           'cases': cases, 'case_count': len(cases),
           'expectations_met': sum(c['expectation_met'] for c in cases),
           'unexpected_acceptances': [c['case'] for c in cases if c['full_verifier']['valid'] and not c['expected_task_certificate_valid']]}
    output = json.loads(args.out.read_text()) if args.out.exists() else {'audit_kind': 'independent_static_implementation_review', 'runs': {}}
    output['runs'][args.label] = run
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({'label': args.label, 'cases': run['case_count'], 'expectations_met': run['expectations_met'],
                      'unexpected_acceptances': run['unexpected_acceptances'], 'fallback_requests_disabled': len(fallback_requests)}, indent=2))
    if args.assert_expectations and run['expectations_met'] != run['case_count']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
