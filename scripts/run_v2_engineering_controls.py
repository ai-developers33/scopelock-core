"""Execute declared reference/unchanged controls and export proof-carrying evidence.

References validate the machinery. They are never counted as model generations.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.pipeline import run_proof_carrying_edit
from scopelock.closure import build_dependency_model
from scopelock.pdg import extract_pdg
from scopelock.region_optimizer import certify_mandatory_closure, verify_region_certificate
from scopelock.experiments.common import code_identity, read_jsonl, sha256_file, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    data, out = root/'data/v2_engineering', root/'results/v2_controls/engineering'
    tasks = read_jsonl(data/'tasks.jsonl')
    specs, evaluators = [json.loads((data/name).read_text()) for name in ('specs.json', 'evaluators.json')]
    identity = code_identity(root)
    summary = {'evidence_kind': 'executed_reference_and_unchanged_controls_not_model_inference',
               'source': identity, 'tasks_sha256': sha256_file(data/'tasks.jsonl'),
               'specs_sha256': sha256_file(data/'specs.json'), 'evaluators_sha256': sha256_file(data/'evaluators.json'),
               'unique_development_tasks': len(tasks), 'controls': []}
    for task in tasks:
        spec, fixture = specs[task['spec_ref']], evaluators[task['oracle_ref']]
        graph = extract_pdg(task['original_source'], task['domain'], context=spec['graph_context'])
        closure = certify_mandatory_closure(build_dependency_model(graph, spec['mandatory_seeds']))
        assert verify_region_certificate(build_dependency_model(graph, spec['mandatory_seeds']), closure)['valid']
        for label, candidate in [('reference', fixture['reference_source']), ('unchanged', task['original_source'])]:
            result = run_proof_carrying_edit(task['original_source'], task['instruction'], task['domain'], spec,
                                            lambda region, attempt, history, candidate=candidate: candidate,
                                            max_generations=1,
                                            model_metadata={'evidence_kind': 'reference_control_no_model'})
            record = result.to_dict()
            record['evidence_kind'] = 'reference_control_no_model'
            path = out/task['task_id']/(label+'.json')
            write_json(path, record)
            summary['controls'].append({'task_id': task['task_id'], 'control': label, 'accepted': result.accepted,
                                        'status': result.status, 'reason': result.abstention_reason,
                                        'raw_path': str(path.relative_to(root)), 'raw_sha256': sha256_file(path),
                                        'conservative_region_units': len(closure['selected_units']),
                                        'optimized_region_units': len(result.adaptive['region']) if result.adaptive else None,
                                        'timings': result.timings})
            print(task['task_id'], label, result.status, result.abstention_reason, flush=True)
    if code_identity(root)['source_sha256'] != identity['source_sha256']:
        raise RuntimeError('Implementation changed during controls; rerun before using this snapshot')
    summary['reference_passes'] = sum(c['accepted'] for c in summary['controls'] if c['control'] == 'reference')
    summary['unchanged_passes'] = sum(c['accepted'] for c in summary['controls'] if c['control'] == 'unchanged')
    summary['complete'] = True
    write_json(out/'summary.json', summary)


if __name__ == '__main__': main()
