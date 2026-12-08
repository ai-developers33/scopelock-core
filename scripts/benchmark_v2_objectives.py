"""Recheck all five objectives on the declared engineering permission models."""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.dependency_constraints import FiniteRepairModel
from scopelock.pdg import extract_pdg
from scopelock.region_optimizer import optimize_region, verify_region_certificate
from scopelock.experiments.common import code_identity, read_jsonl, write_json


def main():
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer
    root = Path(__file__).resolve().parents[1]
    identity = code_identity(root)
    model_id, revision = 'Qwen/Qwen2.5-Coder-3B-Instruct', '488639f1ff808d1d3d0ba301aef8c11461451ec5'
    config = try_to_load_from_cache(model_id, 'tokenizer_config.json', revision=revision)
    if not isinstance(config, str):
        raise FileNotFoundError('Cache the pinned Qwen tokenizer first; this measurement does not fetch mutable assets')
    tokenizer = AutoTokenizer.from_pretrained(str(Path(config).parent), trust_remote_code=False, local_files_only=True)
    specs = json.loads((root/'data/v2_engineering/specs.json').read_text())
    rows = []
    for task in read_jsonl(root/'data/v2_engineering/tasks.jsonl'):
        spec = specs[task['spec_ref']]
        graph = extract_pdg(task['original_source'], task['domain'], context=spec['graph_context'])
        model = FiniteRepairModel.from_dict(spec['region_model'])
        costs = {'units': {u: 1 for u in graph.units},
                 'source_tokens': {u: len(tokenizer.encode(v.source_text, add_special_tokens=False)) for u,v in graph.units.items()},
                 'source_bytes': {u: len(v.source_text.encode()) for u,v in graph.units.items()},
                 'risk': {u: 2 if u in model.seeds else 5 for u in graph.units},
                 'criticality': {u: len(graph.reachable_from({u})) for u in graph.units}}
        measured = replace(model, costs=costs, cost_metadata={
            'source_tokens': {'tokenizer': model_id, 'revision': revision, 'add_special_tokens': False},
            'risk': 'Declared demonstration weights: seed 2, other units 5. Not empirically estimated risk.',
            'criticality': 'Declared weight: reflexive reachable-unit count in extracted graph.'})
        for objective in costs:
            result = optimize_region(measured, objective)
            start = time.perf_counter(); checked = verify_region_certificate(measured, result.certificate)
            elapsed = time.perf_counter()-start
            assert checked['valid'] and checked['status'] == 'CERTIFIED_OPTIMAL'
            rows.append({'task_id': task['task_id'], 'objective': objective, 'model': measured.to_dict(),
                         'result': result.to_dict(), 'independent_check': checked, 'verification_seconds': elapsed})
    if code_identity(root)['source_sha256'] != identity['source_sha256']:
        raise RuntimeError('Source changed during measurement; rerun before using results')
    write_json(root/'results/v2_controls/objectives.json', {'evidence_kind': 'executed_permission_model_controls_not_LLM_results',
               'source': identity, 'unique_models': 3, 'objectives': 5, 'checks': rows,
               'limitations': ['A five-objective comparison is not 15 independent engineering programs.',
                              'These compatible-interface examples may have the same minimizer for every positive objective.',
                              'Risk and criticality weights are explicit normative choices; semantic realizability is checked separately.']})
    print('Checked', len(rows), 'objective/model combinations on 3 development models')


if __name__ == '__main__': main()
