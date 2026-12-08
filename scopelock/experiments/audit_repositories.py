"""Inventory real issue/PR pairs; this does not run the SWE-bench project tests.

SWE-bench Verified is historical reference data, not evidence of uncontaminated
generalization. Its known test-design/contamination concerns are retained in the
manifest. Selection below uses patch structure, never model success.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from .common import sha256_file, write_json, write_jsonl
from .editing import apply_unified_diff
from scopelock.pdg import extract_pdg

REVISION = 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'
SHA256 = 'a45b1fe4e2f0c8390b2b2938ac83e92ed5979000856808f3679c07812e9e6dcd'
URL = f'https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified/resolve/{REVISION}/data/test-00000-of-00001.parquet'


def audit(parquet, out, cache, workers=4):
    import pyarrow.parquet as pq
    if sha256_file(parquet) != SHA256:
        raise ValueError('Dataset digest mismatch')
    rows = pq.read_table(parquet).to_pylist()
    cache.mkdir(parents=True, exist_ok=True)

    def inspect(row):
        paths = re.findall(r'^diff --git a/(.*?) b/(.*?)$', row['patch'], flags=re.M)
        result = {k: row[k] for k in ['instance_id', 'repo', 'base_commit', 'created_at', 'difficulty']}
        result.update(changed_paths=[b for a, b in paths], eligible=False,
                      project_tests_executed=False, evaluation_status='not_run',
                      source_pull_request=f"https://github.com/{row['repo']}/pull/{row['instance_id'].rsplit('-',1)[1]}")
        if len(paths) != 1:
            return {**result, 'reason': 'multiple_files'}
        a, b = paths[0]
        if a != b or not a.endswith('.py') or PurePosixPath(a).is_absolute() or '..' in PurePosixPath(a).parts:
            return {**result, 'reason': 'unsupported_path_or_language'}
        if '--- /dev/null' in row['patch'] or '+++ /dev/null' in row['patch']:
            return {**result, 'reason': 'added_or_deleted_file'}
        try:
            target = cache / (row['instance_id'] + '.py')
            url = f"https://raw.githubusercontent.com/{row['repo']}/{row['base_commit']}/{a}"
            if not target.exists():
                with urllib.request.urlopen(url, timeout=45) as response:
                    target.write_bytes(response.read())
            before = target.read_text()
            patch = row['patch'][row['patch'].index('--- '):]
            after = apply_unified_diff(before, patch)
            trees = [ast.parse(source) for source in [before, after]]
            units = lambda tree: {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            old, new = map(units, trees)
            if set(old) != set(new):
                return {**result, 'reason': 'top_level_unit_addition_or_removal'}
            module = lambda tree: [ast.dump(n, include_attributes=False) for n in tree.body
                                   if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
            if module(trees[0]) != module(trees[1]):
                return {**result, 'reason': 'module_or_import_change'}
            graph = extract_pdg(before, 'python')  # Reject duplicate unit identifiers.
            changed = [u for u in old if ast.dump(old[u], include_attributes=False) != ast.dump(new[u], include_attributes=False)]
            if not changed:
                return {**result, 'reason': 'no_structural_unit_change'}
            result.update(eligible=True, reason='single_python_file_existing_units',
                          source_url=url, source_sha256=hashlib.sha256(before.encode()).hexdigest(),
                          source_chars=len(before), instruction_chars=len(row['problem_statement']),
                          unit_count=len(graph.units), changed_unit_ids=changed,
                          patch_sha256=hashlib.sha256(row['patch'].encode()).hexdigest())
            return result
        except Exception as exc:
            return {**result, 'reason': 'source_or_parser_error', 'error': type(exc).__name__ + ': ' + str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(inspect, rows))
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / 'inventory.jsonl', records)
    eligible = [r for r in records if r['eligible']]
    report = {'dataset': 'princeton-nlp/SWE-bench_Verified', 'revision': REVISION,
              'download_url': URL, 'download_sha256': SHA256, 'instances': len(records),
              'projects': dict(Counter(r['repo'] for r in records)),
              'structurally_eligible_instances': len(eligible),
              'eligible_projects': dict(Counter(r['repo'] for r in eligible)),
              'selection_reasons': dict(Counter(r['reason'] for r in records)),
              'project_test_runs': 0, 'live_model_runs': 0,
              'limitations': ['Structural selection only; context/token budgets have not been verified.',
                             'No Docker project test environments were executed.',
                             'Public historical issues may be present in model training data.',
                             'Known benchmark test-design issues require task-level review; no clean-generalization claim.'],
              'audit_references': ['https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/',
                                   'https://openai.com/index/separating-signal-from-noise-coding-evaluations/',
                                   'https://www.swebench.com/SWE-bench/reference/harness/']}
    write_json(out / 'manifest.json', report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('data/repository_candidates'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    audit(args.parquet, args.out, args.cache, args.workers)


if __name__ == '__main__':
    main()
