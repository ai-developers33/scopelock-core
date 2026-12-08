"""Real GPU inference through the V2 proof-carrying pipeline.

The small development pilot is not the nine-baseline final campaign. All raw
attempts, including abstentions and rejected candidates, remain in the record.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from .common import append_record, code_identity, digest, environment, read_jsonl, sha256_file, write_json
from .live import HFBackend, BudgetError, oracle_preflight
from .protocol import validate_frozen_protocol
from .sandbox import evaluate_isolated, oracle_runtime
from ..automaton import assemble_strict_spliced_artifact, compile_splice_plan
from ..certificates import create_edit_certificate, implementation_versions
from ..constrained_decoder import ConstrainedDecoder, ConstrainedGenerationError, grammar_for_hole
from ..dependency_constraints import FiniteRepairModel
from ..pdg import extract_pdg
from ..pipeline import run_proof_carrying_edit
from ..region_optimizer import optimize_region
from ..semantic_contracts import verify_contracts
from ..verifier import verify_edit_certificate

METHODS = {'Full-Regen', 'Grammar-Only-Localized', 'ScopeLock-V2', 'ScopeLock-V2-NoMask'}
PIPELINE_METHODS = {'ScopeLock-V2', 'ScopeLock-V2-NoMask'}


def _bool_pass(status):
    return status in {'PROVED', 'TESTED'}


def _generation_token_totals(calls):
    """Separate exact observed counts from conservative budget reservations."""
    incomplete = any(c.get('budget_accounting') == 'conservative_full_cap_after_generation_exception'
                     for c in calls)
    observed = sum(c['output_tokens'] if type(c.get('output_tokens')) is int
                   else len(c.get('observed_partial_token_ids', [])) for c in calls)
    charged = sum(c.get('charged_generation_tokens', c.get('output_tokens', 0)) for c in calls)
    return {'output_tokens': None if incomplete else observed,
            'observed_output_tokens': observed, 'budget_charged_tokens': charged,
            'output_token_count_status': 'incomplete_lower_bound_only' if incomplete else 'exact'}


def validate_run_inputs(protocol, tasks, specs, evaluators, review, source, *, review_sha256,
                        specs_sha256, evaluators_sha256):
    """Reject an unfrozen, changed, unreviewed or partially bound experiment."""
    validate_frozen_protocol(protocol, tasks, review, source, review_sha256)
    if protocol.get('frozen') is not True:
        raise ValueError('An independently reviewed frozen V2 protocol is required')
    if protocol.get('protocol_sha256') != digest({k: v for k, v in protocol.items() if k != 'protocol_sha256'}):
        raise ValueError('Protocol content digest mismatch')
    if protocol.get('task_records_sha256') != digest(tasks):
        raise ValueError('Task rows differ from the frozen protocol')
    for key, actual in [('review_sha256', review_sha256), ('specs_sha256', specs_sha256),
                        ('evaluators_sha256', evaluators_sha256)]:
        if protocol.get(key) != actual:
            raise ValueError('Frozen input digest mismatch: ' + key)
    expected_decisions = {'pilot': {'PASS_FOR_PILOT', 'PASS_FOR_MAIN'}, 'main': {'PASS_FOR_MAIN'}}
    if review.get('decision') not in expected_decisions.get(protocol.get('phase'), set()) or review.get('blocking_findings'):
        raise ValueError('Independent review has not cleared this experiment phase')
    if not {'algorithm', 'verification_contracts', 'baseline_implementations'} <= set(review.get('reviewed_components', [])):
        raise ValueError('Independent review does not cover all required components')
    if source.get('source_sha256') != protocol.get('source', {}).get('source_sha256') or source.get('source_sha256') != review.get('source_sha256'):
        raise ValueError('Implementation changed since independent review or protocol freeze')
    if not protocol.get('methods') or not set(protocol['methods']) <= METHODS:
        raise ValueError('A selected method is not implemented by this V2 runner')
    if protocol.get('do_sample') is not False or len(protocol.get('seeds', [])) != 1:
        raise ValueError('This pilot implements one greedy accuracy seed, not pseudo-replicated sampling')
    for field in ('max_total_new_tokens', 'max_hole_tokens', 'max_context_tokens', 'max_generations'):
        if type(protocol.get(field)) is not int or protocol[field] < 1:
            raise ValueError('Positive integer budget required: ' + field)
    if protocol.get('max_refinements', 0) != 0:
        raise ValueError('Live pipeline does not certify un-replayed finite-model refinements')
    for field in ('oracle_timeout_seconds', 'generation_timeout_seconds'):
        value = protocol.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite timeout required: ' + field)
    if protocol.get('device') != 'cuda':
        raise ValueError('This collector records GPU experiments; no CPU substitution')
    model_configs = protocol.get('model_configs', [])
    if not model_configs or any(not re.fullmatch('[0-9a-f]{40}', m.get(k, ''))
                               for m in model_configs for k in ('revision', 'tokenizer_revision')):
        raise ValueError('Immutable model/tokenizer revisions are required')
    if [m['name'] for m in model_configs] != protocol.get('models'):
        raise ValueError('Model names disagree with the frozen configurations')
    task_meta = [{'task_id': t['task_id'], 'dataset': t['dataset'], 'group_id': t['group_id']} for t in tasks]
    if task_meta != protocol.get('tasks') or len({t['task_id'] for t in tasks}) != len(tasks):
        raise ValueError('Task identities do not match the frozen grid')
    for task in tasks:
        required = {'task_id', 'dataset', 'group_id', 'domain', 'original_source', 'instruction',
                    'spec_ref', 'oracle_ref', 'split', 'eligible'}
        if not required <= set(task):
            raise ValueError('Task row is missing required source/provenance fields')
        if task['split'] != ('development' if protocol['phase'] == 'pilot' else 'test') or task['eligible'] is not True:
            raise ValueError('Task split/compatibility does not match the protocol')
        # Task rows are the public, model-facing surface. Reference material must
        # stay in separately hashed evaluator files, never be silently dropped.
        if {'gold_source', 'reference_solution', 'tests', 'test_code', 'gold_units'} & set(task):
            raise ValueError('Hidden evaluator/reference material appears in a model-facing task row')
        if task['spec_ref'] not in specs or task['oracle_ref'] not in evaluators:
            raise ValueError('Task references a missing specification or evaluator')
        spec = specs[task['spec_ref']]
        if spec.get('domain') != task['domain']:
            raise ValueError('Task and normative specification domains differ')
        public = task.get('public_decoding_constraints', {})
        if public != spec.get('decoding_constraints', {}):
            raise ValueError('Public decoding obligations differ from the normative specification')
        graph = extract_pdg(task['original_source'], task['domain'], context=spec.get('graph_context', {}))
        model = FiniteRepairModel.from_dict(spec['region_model'])
        if model.graph_digest != graph.digest() or set(model.units) != set(graph.units):
            raise ValueError('Normative finite model is not bound to the source-derived dependency graph')
        if sorted(model.seeds) != sorted(spec['mandatory_seeds']):
            raise ValueError('Normative seed mismatch')
    return True


class V2HFBackend(HFBackend):
    """Pinned GPU weights with real masks and a shared attempt-wide token budget."""
    evidence_kind = 'live_model_inference'

    def __init__(self, model_config, config):
        super().__init__(model_config, config)
        self.decoder = ConstrainedDecoder(self.tokenizer, self.model.config.vocab_size)
        self.deadline = None

    def start_task(self, seed):
        super().start_task(seed)
        self.deadline = time.monotonic() + self.config['generation_timeout_seconds']

    def generate(self, prompt, max_tokens, purpose, grammar_spec=None):
        call = {'purpose': purpose, 'prompt': prompt, 'requested_max_new_tokens': max_tokens,
                'status': 'started', 'token_mask_requested': grammar_spec is not None,
                'fallback_used': False}
        self.calls.append(call)
        started = time.perf_counter()
        generation_started_flag, budget_accounted, cap, processor = False, False, 0, None
        try:
            remaining = self.config['max_total_new_tokens'] - self.used_tokens
            remaining_time = self.deadline - time.monotonic()
            if remaining <= 0:
                raise BudgetError('Shared attempt generation budget exhausted, including retries')
            if remaining_time <= 0:
                raise TimeoutError('Shared attempt generation time budget exhausted')
            cap = min(max_tokens, remaining)
            messages = [{'role': 'user', 'content': prompt}]
            rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(rendered, return_tensors='pt', add_special_tokens=False)
            n_input = int(inputs['input_ids'].shape[1])
            call.update(messages=messages, rendered_prompt=rendered, input_tokens=n_input, max_new_tokens=cap)
            if n_input + cap > self.config['max_context_tokens']:
                raise BudgetError('Context budget would truncate an input or output; no hidden truncation')
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            processor = self.decoder.processor(grammar_spec, n_input) if grammar_spec is not None else None
            call['tokenize_and_compile_seconds'] = time.perf_counter() - started
            kwargs = {'max_new_tokens': cap, 'max_time': remaining_time, 'do_sample': False,
                      'num_beams': 1, 'num_return_sequences': 1, 'use_cache': True, 'min_new_tokens': 0,
                      'eos_token_id': self.tokenizer.eos_token_id, 'pad_token_id': self.tokenizer.eos_token_id,
                      'forced_eos_token_id': None}
            if processor is not None:
                kwargs['logits_processor'] = [processor]
            self.sync(); generation_started = time.perf_counter()
            generation_started_flag = True
            with self.torch.inference_mode():
                outputs = self.model.generate(**inputs, **kwargs)
            self.sync()
            call['generation_seconds'] = time.perf_counter() - generation_started
            ids = outputs[0, n_input:].tolist()
            self.used_tokens += len(ids)
            budget_accounted = True
            raw = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            call.update(output_token_ids=ids, output_tokens=len(ids), raw_output=raw,
                        stopped_at_cap=len(ids) >= cap, time_budget_expired=time.monotonic() >= self.deadline)
            if processor is not None:
                # Save telemetry even when a cap stops the parser mid-structure.
                call['mask_telemetry'] = {'mask_invocations': processor.invocations,
                                          'mask_seconds': processor.mask_seconds,
                                          'mask_cache_hits': processor.mask_cache_hits}
                call['decoding'] = processor.validate_completion(ids)
                raw = call['decoding']['text']
            call['status'] = 'ok'
            return raw
        except Exception as exc:
            if generation_started_flag and not budget_accounted:
                # A thrown generate() call may have emitted tokens that were
                # never returned. Charge the whole reserved cap so retries
                # cannot exceed the predeclared aggregate token budget.
                self.used_tokens += cap
                call['charged_generation_tokens'] = cap
                call['budget_accounting'] = 'conservative_full_cap_after_generation_exception'
                if processor is not None:
                    call['observed_partial_token_ids'] = list(processor.tokens)
            call.update(status='error', exception_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            call['wall_seconds'] = time.perf_counter() - started


def extract_source_response(raw):
    """Remove one complete Markdown wrapper only; never repair source syntax."""
    if not raw.lstrip().startswith('```'):
        return raw, 'none'
    lines = raw.splitlines(keepends=True)
    first = next((i for i, line in enumerate(lines) if line.strip()), None)
    last = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip()), None)
    if first is None or last is None or first == last or lines[last].strip() != '```':
        raise ValueError('Incomplete or malformed code fence')
    if not re.fullmatch(r'```[A-Za-z0-9_-]*\s*', lines[first].strip()):
        raise ValueError('Malformed opening code fence')
    body = ''.join(lines[first + 1:last])
    if any(line.strip().startswith('```') for line in body.splitlines()):
        raise ValueError('Multiple code fences are not a single source response')
    return body, 'single_complete_markdown_wrapper'


def task_prompt(task, purpose, unit=None, history=()):
    """Strict whitelist: original, instruction, public obligations and safe feedback."""
    feedback = []
    for event in history:
        if event.get('event') == 'validation':
            outcome = event.get('validation', event.get('outcome', {}))
            feedback += [str(c.get('category', 'validation_failed'))
                         for c in outcome.get('counterexamples', [])]
        elif event.get('event') == 'generation_error':
            feedback.append('generation_format_or_budget_failed')
    scope = ('Return the complete updated artifact.' if unit is None else
             f'Return exactly the complete source for the existing unit {unit}; preserve its identity and terminal newline.')
    return ('Apply the instruction. Output source code only, with no explanatory prose. '
            'For Python use four-space indentation.\n'
            f'Instruction:\n{task["instruction"]}\n'
            f'Original artifact:\n{task["original_source"]}\n'
            'Public decoding/interface obligations:\n' + json.dumps(task.get('public_decoding_constraints', {}), sort_keys=True) + '\n'
            f'Output scope: {scope}\n'
            'Previous candidate feedback categories: ' + json.dumps(sorted(set(feedback))) + '\n')


def _localized_candidate(task, spec, region, backend, config, attempt, history, *, grammar_only, masking, metadata):
    graph = extract_pdg(task['original_source'], task['domain'], context=spec.get('graph_context', {}))
    plan = compile_splice_plan(graph, set(region))
    holes = {}
    for hole in plan.holes:
        unit = hole.unit_ids[0]
        declaration = task.get('public_decoding_constraints', {}).get(unit, {})
        constraints = declaration.get('constraints', {})
        grammar = grammar_for_hole(hole.original_text, task['domain'], hole.unit_ids, constraints,
                                   grammar_only=grammar_only) if masking else None
        prompt = task_prompt(task, 'localized', unit, history)
        raw = backend.generate(prompt, config['max_hole_tokens'], f'attempt:{attempt}:hole:{unit}', grammar_spec=grammar)
        code, extraction = extract_source_response(raw)
        if backend.calls:
            backend.calls[-1]['format_extraction'] = extraction
        holes[hole.hole_index] = code
        if masking and backend.calls and 'decoding' in backend.calls[-1]:
            metadata.setdefault('holes', {})[unit] = backend.calls[-1]['decoding']
    return assemble_strict_spliced_artifact(plan, holes)


def functional_evaluation(task, candidate, fixture, oracle_python, timeout):
    """Evaluate after generation; evaluator data never enters a model prompt."""
    if fixture.get('kind') == 'v2_declared_contracts':
        contracts = fixture.get('contracts')
        if not isinstance(contracts, list) or not contracts or any(c.get('role') != 'target' for c in contracts):
            raise ValueError('Functional evaluator requires nonempty target-only contracts')
        results = verify_contracts(task['original_source'], candidate, task['domain'], contracts,
                                   oracle_python=oracle_python, timeout=timeout)
        statuses = {r.status for r in results}
        return {'status': 'oracle_error' if 'UNKNOWN' in statuses else 'ok',
                'target_pass': all(_bool_pass(r.status) for r in results),
                'contracts': [r.to_dict() for r in results],
                'evidence_kind': 'post_generation_declared_contract_evaluation'}
    if fixture.get('kind') not in {'canitedit', 'legacy'}:
        raise ValueError('Unknown functional evaluator kind')
    safe = {k: v for k, v in fixture.items() if k not in {'gold_source', 'collateral_mutations'}}
    return evaluate_isolated({'candidate': candidate, 'fixture': safe}, timeout, python_executable=oracle_python)


def _baseline_certificate(task, spec, candidate, optimum, model_config, oracle_python, metadata):
    # A comparator can generate with a weaker grammar and nevertheless satisfy
    # the required final language. Retain its actual grammar as generation
    # telemetry, not as a false claim that it used the normative strict grammar.
    baseline_metadata = {'generation_holes': metadata.get('holes', {}),
                         'historical_mask_application': 'telemetry_only'}
    certificate = create_edit_certificate(task['original_source'], candidate, task['instruction'], task['domain'],
                                          spec['mandatory_seeds'], optimum.region, spec['region_model'], optimum.certificate,
                                          spec['contracts'], model_metadata=model_config, expected_spec=spec,
                                          decoding_metadata=baseline_metadata, oracle_python=oracle_python)
    report = verify_edit_certificate(certificate, task['original_source'], candidate, task['instruction'],
                                     expected_spec=spec, oracle_python=oracle_python)
    return certificate, report


def run_attempt(task, spec, fixture, method, seed, backend, config, model_config, source_sha256, oracle_python=None):
    """One task/model/method attempt; retries share the backend's single budget."""
    if method not in METHODS:
        raise ValueError('Unknown V2 method')
    backend.start_task(seed)
    started = time.perf_counter()
    row = {'task_id': task['task_id'], 'dataset': task['dataset'], 'group_id': task['group_id'],
           'domain': task['domain'], 'model': model_config['name'], 'method': method, 'seed': seed,
           'revision': model_config['revision'], 'tokenizer_revision': model_config['tokenizer_revision'],
           'source_sha256': source_sha256, 'protocol_sha256': config['protocol_sha256'],
           'evidence_kind': getattr(backend, 'evidence_kind', 'test_backend_not_live_inference'),
           'original_source': task['original_source'], 'instruction': task['instruction'],
           'specification_sha256': digest(spec), 'public_decoding_constraints': task.get('public_decoding_constraints', {}),
           'status': 'failed', 'candidate': None, 'certificate': None, 'verification': None,
           'metrics': {'target_pass': False, 'joint_success': False, 'certified_success': False}}
    metadata, candidate, delivered, certificate, report = {'holes': {}}, None, False, None, None
    try:
        model = FiniteRepairModel.from_dict(spec['region_model'])
        optimum = optimize_region(model, spec['objective'])
        if not optimum.feasible:
            raise ValueError('Normative region model is infeasible')
        row['authorized_region'] = list(optimum.region)
        row['region_optimization'] = optimum.to_dict()
        if method in PIPELINE_METHODS:
            def generate(region, attempt, history):
                return _localized_candidate(task, spec, region, backend, config, attempt, history,
                                            grammar_only=False, masking=method != 'ScopeLock-V2-NoMask', metadata=metadata)
            pipeline = run_proof_carrying_edit(task['original_source'], task['instruction'], task['domain'], spec, generate,
                                               max_generations=config['max_generations'], max_refinements=0,
                                               model_metadata=model_config, oracle_python=oracle_python,
                                               decoding_metadata=metadata)
            row['pipeline'] = pipeline.to_dict()
            candidate, delivered = pipeline.candidate, pipeline.accepted
            certificate, report = pipeline.certificate, pipeline.verification
            row['status'] = 'certified' if delivered else 'abstained'
            row['generated_region'] = list(optimum.region)
        else:
            if method == 'Full-Regen':
                raw = backend.generate(task_prompt(task, 'full'), config['max_total_new_tokens'], 'full_regeneration')
                candidate, extraction = extract_source_response(raw)
                if backend.calls: backend.calls[-1]['format_extraction'] = extraction
                row['generated_region'] = sorted(model.units)
            else:
                region = tuple(sorted(spec['mandatory_seeds']))
                candidate = _localized_candidate(task, spec, region, backend, config, 1, (),
                                                  grammar_only=True, masking=True, metadata=metadata)
                row['generated_region'] = list(region)
            delivered, row['status'] = True, 'completed'
            try:
                certificate, report = _baseline_certificate(task, spec, candidate, optimum, model_config, oracle_python, metadata)
            except Exception as exc:
                report = {'accepted': False, 'valid': False, 'status': 'REJECTED',
                          'errors': [type(exc).__name__ + ': ' + str(exc)], 'verification': {}}
        row.update(candidate=candidate, certificate=certificate, verification=report, decoding=metadata)
        if candidate is not None:
            oracle = functional_evaluation(task, candidate, fixture, oracle_python, config['oracle_timeout_seconds'])
            if fixture.get('kind') == 'v2_declared_contracts':
                validation_targets = [c for c in spec['contracts'] if c.get('role') == 'target']
                oracle['target_contracts_identical_to_pipeline'] = fixture.get('contracts') == validation_targets
                oracle['independence_note'] = 'A separate evaluator file does not establish statistical or data independence from validation contracts.'
            row['oracle'] = oracle
            target = oracle.get('target_pass') is True
            layers = (report or {}).get('verification', {})
            structural = layers.get('structural', {}).get('status') == 'PROVED'
            interface = _bool_pass(layers.get('interface', {}).get('status'))
            semantic = _bool_pass(layers.get('semantic', {}).get('status'))
            row['candidate_metrics'] = {'target_pass': target, 'structural_preservation': structural,
                                         'interface_compatibility': interface, 'semantic_preservation_supported': semantic}
            if oracle.get('status') != 'ok':
                row['status'], delivered = 'oracle_error', False
            row['metrics'] = {'target_pass': delivered and target,
                              'joint_success': delivered and target and structural and interface and semantic,
                              'certified_success': delivered and target and (report or {}).get('status') == 'CERTIFIED_MODEL_RELATIVE'}
        row['certification_status'] = (report or {}).get('status', 'NOT_ISSUED')
        row['generation_accepted'] = delivered
    except Exception as exc:
        row.update(status='timeout' if isinstance(exc, TimeoutError) else 'invalid' if isinstance(exc, (ValueError, SyntaxError, ConstrainedGenerationError)) else 'failed',
                   exception_type=type(exc).__name__, error=str(exc), candidate=candidate,
                   certificate=certificate, verification=report)
    finally:
        row.update(end_to_end_seconds=time.perf_counter() - started, calls=backend.calls,
                   input_tokens=sum(c.get('input_tokens', 0) for c in backend.calls),
                   **_generation_token_totals(backend.calls), **backend.memory())
        row['failure_denominator_policy'] = 'All frozen attempts retained; abstentions have false end-to-end metrics and separate candidate metrics.'
    return row


def collect(args):
    root = Path(__file__).resolve().parents[2]
    protocol = json.loads(args.protocol.read_text())
    tasks, specs, evaluators = read_jsonl(args.tasks), json.loads(args.specs.read_text()), json.loads(args.evaluators.read_text())
    review, source = json.loads(args.review.read_text()), code_identity(root)
    validate_run_inputs(protocol, tasks, specs, evaluators, review, source,
                        review_sha256=sha256_file(args.review), specs_sha256=sha256_file(args.specs),
                        evaluators_sha256=sha256_file(args.evaluators))
    model = next((m for m in protocol['model_configs'] if m['name'] == args.model), None)
    if model is None: raise ValueError('Model is not registered in this protocol')
    jobs = [(t, m, s) for t in tasks for m in protocol['methods'] for s in protocol['seeds']]
    random.Random(protocol['order_seed']).shuffle(jobs)
    source.pop('dirty', None)
    identity = {'protocol': protocol, 'selected_model': model, 'source': source,
                'environment': environment(), 'implementation_versions': implementation_versions(),
                'oracle_environment': oracle_runtime(args.oracle_python),
                'tasks_sha256': sha256_file(args.tasks), 'specs_sha256': sha256_file(args.specs),
                'evaluators_sha256': sha256_file(args.evaluators), 'review_sha256': sha256_file(args.review)}
    run_hash = digest(identity)
    out = args.out / (args.model + '_' + run_hash[:16])
    if args.plan_only:
        print(json.dumps({'run_hash': run_hash, 'out': str(out), 'expected_records': len(jobs),
                          'unique_tasks': len(tasks), 'model': args.model, 'methods': protocol['methods']}, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    manifest_path, records_path = out / 'manifest.json', out / 'records.jsonl'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('identity') != identity or manifest.get('run_hash') != run_hash:
            raise RuntimeError('Immutable resume identity mismatch')
    else:
        write_json(manifest_path, {'run_hash': run_hash, 'identity': identity, 'status': 'prepared',
                                   'expected_records': len(jobs), 'evidence_kind': 'live_model_inference'})
    old = read_jsonl(records_path) if records_path.exists() else []
    expected = {(t['task_id'], m, s) for t, m, s in jobs}
    completed = {(r['task_id'], r['method'], r['seed']) for r in old}
    if len(completed) != len(old) or not completed <= expected or any(r.get('run_hash') != run_hash for r in old):
        raise RuntimeError('Duplicate, unexpected or incompatible resume records')
    write_json(out / 'oracle_preflight.json', oracle_preflight(python_executable=args.oracle_python))
    (out / 'environment.lock').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    (out / 'oracle_environment.lock').write_text(subprocess.check_output([oracle_runtime(args.oracle_python)['executable'], '-m', 'pip', 'freeze'], text=True))
    backend = V2HFBackend(model, protocol)
    write_json(out / 'hardware.json', {**backend.hardware, 'model_load_seconds': backend.load_seconds})
    backend.start_task(protocol['seeds'][0])
    backend.generate('Write a Python function that returns its input. Source only.', 32, 'warmup')
    write_json(out / 'warmup.json', {'calls': backend.calls, 'excluded_from_task_metrics': True})
    for task, method, seed in jobs:
        key = task['task_id'], method, seed
        if key in completed: continue
        if code_identity(root)['source_sha256'] != source['source_sha256']:
            raise RuntimeError('Implementation changed during collection')
        row = run_attempt(task, specs[task['spec_ref']], evaluators[task['oracle_ref']], method, seed,
                          backend, protocol, model, source['source_sha256'], args.oracle_python)
        row['run_hash'] = run_hash
        append_record(records_path, row); completed.add(key)
        print(f"{len(completed)}/{len(jobs)} {task['task_id']} {method}: {row['status']} target={row['metrics']['target_pass']} certificate={row.get('certification_status')}", flush=True)
    manifest = json.loads(manifest_path.read_text())
    manifest.update(status='complete', completed_records=len(completed))
    write_json(manifest_path, manifest)
    print('Run output:', out.resolve(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'tasks', 'specs', 'evaluators', 'review'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out', type=Path, default=Path('results/v2_live'))
    p.add_argument('--oracle-python')
    p.add_argument('--plan-only', action='store_true')
    collect(p.parse_args())


if __name__ == '__main__':
    main()
