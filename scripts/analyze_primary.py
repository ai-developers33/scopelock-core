"""Add predeclared functional-pass and matched-success latency contrasts to a live run."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.experiments.analyze import analyze, cluster_interval
from scopelock.experiments.common import read_jsonl, write_json


def analyze_primary(run: Path):
    summary = analyze(run)  # Enforces the complete paired task/method/seed grid.
    manifest = json.loads((run / 'manifest.json').read_text())
    config = manifest['identity']['config']
    if not config.get('protocol_frozen') or not config.get('primary_analysis'):
        raise ValueError('This analysis requires a frozen primary protocol')
    if config['primary_analysis']['metric'] != 'target_pass':
        raise ValueError('Unexpected primary metric')
    rows = read_jsonl(run / 'records.jsonl')
    reference = {(r['task_id'], r['seed']): r for r in rows if r['method'] == 'Full-Regen'}
    scoped = [r for r in rows if r['method'] == 'ScopeLock']
    deltas, groups, matched, discordance = [], [], [], {'scope_only': 0, 'full_only': 0, 'both': 0, 'neither': 0}
    for scope in scoped:
        full = reference[(scope['task_id'], scope['seed'])]
        a, b = bool(scope['oracle'].get('target_pass')), bool(full['oracle'].get('target_pass'))
        deltas.append(int(a) - int(b)); groups.append(scope['group_id'])
        discordance['both' if a and b else 'scope_only' if a else 'full_only' if b else 'neither'] += 1
        if bool(scope['oracle'].get('joint_success')) and bool(full['oracle'].get('joint_success')):
            matched.append({'task_id': scope['task_id'], 'seed': scope['seed'],
                            'scope_seconds': scope['end_to_end_seconds'], 'full_seconds': full['end_to_end_seconds'],
                            'full_over_scope_ratio': full['end_to_end_seconds'] / scope['end_to_end_seconds']})
    primary = {'metric': 'functional_target_pass', 'contrast': 'ScopeLock minus Full-Regen',
               'paired_difference': cluster_interval(deltas, groups), 'discordant_pairs': discordance,
               'task_count': len(scoped), 'independent_programs': len(set(groups)),
               'matched_joint_success_latency': {'count': len(matched), 'pairs': matched,
                   'median_full_over_scope_ratio': float(np.median([r['full_over_scope_ratio'] for r in matched])) if matched else None,
                   'interpretation': 'Descriptive conditional comparison only; joint-success selection is not an unconditional speedup estimate.'},
               'interpretation': ['The primary endpoint uses original functional tests, not the AST preservation proxy.',
                                  'Public benchmark provenance does not establish absence from model training data.',
                                  'No familywise significance claim across models or secondary endpoints.',
                                  'All failures remain in accuracy denominators; no post-inference case exclusions.']}
    summary['primary_analysis'] = primary
    write_json(run / 'primary_analysis.json', summary)
    return primary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    print(json.dumps(analyze_primary(parser.parse_args().run), indent=2))
