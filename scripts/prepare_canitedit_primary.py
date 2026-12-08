"""Rebuild the frozen 70-program descriptive cohort without inspecting model outcomes."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.experiments.common import read_jsonl, sha256_file, write_json


def prepare(source: Path, out: Path, protocol: Path):
    config = json.loads(protocol.read_text())
    cohort = config['cohort']
    excluded = set(cohort['excluded_from_74'])
    tasks = sorted((r for r in read_jsonl(source / 'tasks.jsonl')
                    if r['eligible'] and r['style'] == cohort['instruction_style']
                    and r['group_id'] not in excluded),
                   key=lambda r: int(r['group_id'].split('_')[-1]))
    if len(tasks) != cohort['programs'] or len({r['group_id'] for r in tasks}) != len(tasks):
        raise ValueError('Cohort size or program independence differs from frozen protocol')
    fixtures = json.loads((source / 'evaluator.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    content = ''.join(json.dumps(r, sort_keys=True, separators=(',', ':')) + '\n' for r in tasks)
    (out / 'tasks.jsonl').write_text(content)
    write_json(out / 'evaluator.json', {r['oracle_ref']: fixtures[r['oracle_ref']] for r in tasks})
    for filename, field in [('tasks.jsonl', 'tasks_sha256'), ('evaluator.json', 'evaluator_sha256')]:
        if sha256_file(out / filename) != cohort[field]:
            raise ValueError('Derived data differs from frozen digest: ' + filename)
    return {'programs': len(tasks), 'tasks_sha256': sha256_file(out / 'tasks.jsonl'),
            'evaluator_sha256': sha256_file(out / 'evaluator.json')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/canitedit'))
    parser.add_argument('--out', type=Path, default=Path('data/canitedit_primary'))
    parser.add_argument('--protocol', type=Path, default=Path('configs/canitedit_primary.json'))
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.out, args.protocol), indent=2))
