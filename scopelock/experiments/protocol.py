"""Freeze an experiment only after a matching independent implementation review."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .common import code_identity, digest, sha256_file, write_json


def freeze_protocol(template, task_rows, review, source, review_sha256):
    if template.get('frozen'):
        raise ValueError('Start from an unfrozen template; do not overwrite an existing protocol')
    phase = template.get('phase')
    accepted = {'pilot': {'PASS_FOR_PILOT', 'PASS_FOR_MAIN'}, 'main': {'PASS_FOR_MAIN'}}
    if phase not in accepted or review.get('decision') not in accepted[phase]:
        raise ValueError('Independent review has not approved this experiment phase')
    if review.get('blocking_findings'):
        raise ValueError('Independent review contains unresolved blocking findings')
    if review.get('source_sha256') != source.get('source_sha256'):
        raise ValueError('Source changed since the independent review')
    required = {'algorithm', 'verification_contracts', 'baseline_implementations'}
    if not required <= set(review.get('reviewed_components', [])):
        raise ValueError('Review must inspect algorithms, contracts and baselines')
    models = template.get('model_configs', [])
    if not models or any(not re.fullmatch('[0-9a-f]{40}', m.get(field, ''))
                         for m in models for field in ('revision', 'tokenizer_revision')):
        raise ValueError('All model and tokenizer revisions must be immutable commits')
    model_names = [m.get('name') for m in models]
    if any(not isinstance(n, str) or not n for n in model_names) or len(set(model_names)) != len(model_names):
        raise ValueError('Models need unique nonempty names')
    seeds = template.get('seeds', [])
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Use a nonempty list of distinct integer seeds')
    if template.get('primary_metric') not in {'target_pass', 'joint_success', 'certified_success'}:
        raise ValueError('Declare a supported primary metric')
    if phase == 'main' and len(models) < 3:
        raise ValueError('Main protocol requires three models; use a labeled pilot for a smaller run')
    if not task_rows:
        raise ValueError('No tasks selected')
    if len({r['task_id'] for r in task_rows}) != len(task_rows):
        raise ValueError('Duplicate task IDs')
    if any(r.get('split') != ('development' if phase == 'pilot' else 'test') for r in task_rows):
        raise ValueError('Pilot/main split mismatch')
    if any(not r.get('eligible') for r in task_rows):
        raise ValueError('Compatibility failures must be resolved or predeclared before freeze')
    method_registry = template.get('method_registry', {})
    methods = template.get('methods', [])
    if len(set(methods)) != len(methods) or template.get('baseline') not in methods:
        raise ValueError('Declare distinct methods and a selected baseline')
    if not methods or any(not method_registry.get(m, {}).get('implemented') for m in methods):
        raise ValueError('Every selected method needs an implemented registry entry')
    if any(method_registry[m].get('kind') == 'approximation' and method_registry[m].get('claims_faithful_reproduction')
           for m in methods):
        raise ValueError('An approximation cannot claim faithful published reproduction')
    if phase == 'pilot':
        scope = review.get('approved_pilot_scope', {})
        if not scope:
            raise ValueError('Pilot approval requires an explicit reviewed scope')
        if scope.get('template_sha256') != digest({**template, 'frozen': False}):
            raise ValueError('Pilot configuration differs from the exact reviewed template')
        if not set(t['task_id'] for t in task_rows) <= set(scope.get('task_ids', [])):
            raise ValueError('Pilot tasks exceed the reviewed scope')
        if scope.get('task_records_sha256') != digest(task_rows):
            raise ValueError('Pilot task contents differ from the reviewed task records')
        if not set(methods) <= set(scope.get('methods', [])) or not set(seeds) <= set(scope.get('seeds', [])):
            raise ValueError('Pilot methods or seeds exceed the reviewed scope')
        if not set(model_names) <= set(scope.get('model_names', [])) or len(models) > scope.get('max_models', 0):
            raise ValueError('Pilot models exceed the reviewed scope')
        for field in ('max_generations', 'max_total_new_tokens', 'max_context_tokens'):
            value = template.get(field)
            if type(value) is not int or value < 1 or value > scope.get(field, 0):
                raise ValueError('Pilot budget exceeds the reviewed scope: ' + field)
        for field in ('specs_sha256', 'evaluators_sha256'):
            if template.get(field) != scope.get(field) or not template.get(field):
                raise ValueError('Pilot specifications/evaluators differ from the reviewed files')
    if phase == 'main':
        roles = {method_registry[m].get('role') for m in methods}
        required_roles = {'full_regeneration', 'prompt_constrained', 'unified_diff', 'local_ast',
                          'conservative_dependency', 'grammar_only', 'published_dependency',
                          'published_localized', 'scopelock_v2'}
        if not required_roles <= roles:
            raise ValueError('Main protocol is missing a required baseline or ScopeLock V2 role')
        for method in methods:
            entry = method_registry[method]
            if entry.get('role') in {'published_dependency', 'published_localized'}:
                if entry.get('kind') not in {'published_faithful', 'published_scaffold_adapted'} or not re.fullmatch('[0-9a-f]{40}', entry.get('source_commit', '')):
                    raise ValueError('Published comparisons require an audited pinned upstream implementation')
                if method not in review.get('inspected_published_methods', []):
                    raise ValueError('Published baseline has not been independently inspected')
        if not any(t.get('provenance_kind') in {'public', 'derived_public'} for t in task_rows):
            raise ValueError('Main evaluation requires independent public benchmark tasks')
        if any(t.get('provenance_kind') not in {'public', 'derived_public'} for t in task_rows):
            raise ValueError('Keep synthetic controls separate from the primary public evaluation')
        if any(not t.get('oracle_controls_passed') for t in task_rows):
            raise ValueError('Public main tasks require executed reference and unchanged controls')
        if any(t.get('main_campaign_eligible') is not True for t in task_rows):
            raise ValueError('Source compatibility alone does not establish main-campaign readiness')
    config = {**template, 'frozen': True, 'source': dict(source),
              'review_sha256': review_sha256, 'review_decision': review['decision'],
              'models': [m['name'] for m in models],
              'tasks': [{k: r[k] for k in ('task_id', 'dataset', 'group_id')} for r in task_rows],
              'task_records_sha256': digest(task_rows)}
    config['source'].pop('dirty', None)
    config['protocol_sha256'] = digest(config)
    return config


def validate_frozen_protocol(protocol, task_rows, review, current_source, review_sha256):
    """Reapply the exact approval scope at runtime, not just at initial freezing."""
    if not protocol.get('frozen'):
        raise ValueError('Runtime requires a frozen protocol')
    if protocol.get('protocol_sha256') != digest({k: v for k, v in protocol.items() if k != 'protocol_sha256'}):
        raise ValueError('Frozen protocol digest mismatch')
    if current_source.get('source_sha256') != protocol.get('source', {}).get('source_sha256'):
        raise ValueError('Runtime implementation differs from the reviewed source')
    if protocol.get('review_sha256') != review_sha256:
        raise ValueError('Runtime review differs from the review bound at freezing')
    generated = {'protocol_sha256', 'source', 'review_sha256', 'review_decision', 'models',
                 'tasks', 'task_records_sha256'}
    template = {k: v for k, v in protocol.items() if k not in generated}
    template['frozen'] = False
    expected = freeze_protocol(template, task_rows, review, protocol['source'], review_sha256)
    if expected != protocol:
        raise ValueError('Frozen protocol no longer matches the exact reviewed scope')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Choose a new protocol path; frozen protocols are immutable')
    result = freeze_protocol(json.loads(args.template.read_text()),
                             [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()],
                             json.loads(args.review.read_text()), code_identity(Path(__file__).resolve().parents[2]),
                             sha256_file(args.review))
    write_json(args.out, result)
    print(json.dumps({'protocol_sha256': result['protocol_sha256'], 'tasks': len(result['tasks']),
                      'models': result['models'], 'methods': result['methods']}))


if __name__ == '__main__':
    main()
