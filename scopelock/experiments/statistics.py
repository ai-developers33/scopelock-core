"""Paired, program-level analysis for a complete preregistered live result grid.

Accuracy failures and abstentions stay in the denominator. Timing comparisons
conditional on success are explicitly secondary. This module performs no model
inference and cannot convert synthetic records into evidence of an experiment.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from .common import digest


def holm_adjust(p_values: list[float]) -> list[float]:
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError('p-values must be in [0, 1]')
    order = sorted(range(len(p_values)), key=lambda i: (p_values[i], i))
    adjusted = [0.0] * len(order)
    previous = 0.0
    for rank, idx in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * p_values[idx]))
        adjusted[idx] = previous
    return adjusted


def exact_mcnemar(method_only: int, baseline_only: int) -> float:
    if any(type(n) is not int or n < 0 for n in (method_only, baseline_only)):
        raise ValueError('Discordance counts must be nonnegative integers')
    total = method_only + baseline_only
    if not total:
        return 1.0
    # Integer arithmetic avoids overflow in 2**n for large discordance counts.
    numerator = sum(math.comb(total, k) for k in range(min(method_only, baseline_only) + 1))
    return min(1.0, 2 * numerator / (1 << total))


def _quantile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def program_means(values, groups):
    if len(values) != len(groups) or not values:
        raise ValueError('Nonempty aligned values and program groups required')
    buckets = defaultdict(list)
    for value, group in zip(values, groups):
        if not math.isfinite(value):
            raise ValueError('Non-finite measurement')
        buckets[group].append(value)
    return [statistics.fmean(buckets[key]) for key in sorted(buckets)]


def paired_program_bootstrap(values, groups, *, draws=10000, seed=20261207):
    means = program_means(values, groups)
    if draws < 100:
        raise ValueError('Use at least 100 bootstrap draws')
    result = {'estimate': statistics.fmean(means), 'independent_programs': len(means),
              'observations': len(values), 'weighting': 'equal weight per original program',
              'draws': draws, 'seed': seed, 'ci95': None}
    if len(means) < 10:
        result['interval_status'] = 'suppressed: fewer than 10 independent program groups'
        return result
    rng = random.Random(seed)
    replicates = [statistics.fmean(rng.choices(means, k=len(means))) for _ in range(draws)]
    result.update(ci95=[_quantile(replicates, .025), _quantile(replicates, .975)],
                  interval_status='paired program bootstrap percentile interval')
    return result


def paired_permutation(values, groups, *, draws=20000, seed=20261207):
    means = program_means(values, groups)
    observed = abs(statistics.fmean(means))
    if len(means) <= 18:
        statistics_null = (abs(sum(v * s for v, s in zip(means, signs)) / len(means))
                           for signs in itertools.product((-1, 1), repeat=len(means)))
        total = 1 << len(means)
        extreme = sum(value >= observed - 1e-12 for value in statistics_null)
        p_value, method = extreme / total, 'exact paired program sign permutation'
    else:
        rng = random.Random(seed)
        extreme = sum(abs(sum(v * rng.choice((-1, 1)) for v in means) / len(means))
                      >= observed - 1e-12 for _ in range(draws))
        total = draws
        p_value, method = (extreme + 1) / (draws + 1), 'Monte Carlo paired program sign permutation'
    return {'p_value': p_value, 'method': method, 'permutations': total, 'seed': seed,
            'assumption': 'paired outcomes exchangeable under the null; program groups independent'}


def _outcome(row, metric):
    value = row.get('metrics', {}).get(metric, row.get('oracle', {}).get(metric))
    if row.get('status') in ('failed', 'abstained', 'timeout', 'invalid', 'oracle_error'):
        if value is True:
            raise ValueError('A failed or abstained method cannot claim end-to-end success; use a separate candidate metric')
        return False
    if type(value) is not bool:
        raise ValueError(f'Missing or non-Boolean {metric} outcome for {row.get("task_id")}')
    return value


def analyze_grid(records, protocol):
    """Require exact task/model/method/seed coverage before computing conclusions."""
    if not protocol.get('frozen'):
        raise ValueError('Analysis requires a frozen protocol')
    if protocol.get('protocol_sha256') != digest({k: v for k, v in protocol.items() if k != 'protocol_sha256'}):
        raise ValueError('Protocol digest does not match its contents')
    tasks = protocol['tasks']  # [{task_id, dataset, group_id}]
    methods, models, seeds = protocol['methods'], protocol['models'], protocol['seeds']
    if len(set(t['task_id'] for t in tasks)) != len(tasks):
        raise ValueError('Protocol has duplicate task IDs')
    if any(len(set(x)) != len(x) for x in (methods, models, seeds)):
        raise ValueError('Duplicate protocol methods, models, or seeds')
    expected = {(t['task_id'], model, method, seed)
                for t in tasks for model in models for method in methods for seed in seeds}
    rows, task_meta = {}, {t['task_id']: t for t in tasks}
    model_configs = {m['name']: m for m in protocol['model_configs']}
    for row in records:
        key = row['task_id'], row['model'], row['method'], row['seed']
        if key in rows or key not in expected:
            raise ValueError('Duplicate or unregistered result record')
        if row.get('evidence_kind') != 'live_model_inference':
            raise ValueError('Only real model inference records belong in a live comparison')
        if row.get('protocol_sha256') != protocol['protocol_sha256']:
            raise ValueError('Mixed or unbound protocol identity')
        if row.get('status') not in {'completed', 'certified', 'failed', 'abstained', 'timeout', 'invalid', 'oracle_error'}:
            raise ValueError('Unknown or unfinished result status')
        if row.get('source_sha256') != protocol['source']['source_sha256']:
            raise ValueError('Result source differs from the frozen implementation')
        model_config = model_configs[row['model']]
        if any(row.get(field) != model_config[field] for field in ('revision', 'tokenizer_revision')):
            raise ValueError('Result model/tokenizer differs from the frozen revision')
        meta = task_meta[row['task_id']]
        if row.get('dataset') != meta['dataset'] or row.get('group_id') != meta['group_id']:
            raise ValueError('Dataset or independent-program identity mismatch')
        rows[key] = row
    if rows.keys() != expected:
        raise ValueError(f'Incomplete grid: {len(rows)} of {len(expected)} records')
    baseline, metric = protocol['baseline'], protocol['primary_metric']
    if baseline not in methods:
        raise ValueError('Baseline absent from protocol')
    output = {'schema_version': 1, 'protocol_sha256': protocol['protocol_sha256'],
              'records': len(rows), 'unique_tasks': len(tasks),
              'independent_programs': len({(t['dataset'], t['group_id']) for t in tasks}),
              'comparisons': [], 'interpretation': [
                  'Failures, invalid generations, timeouts and abstentions remain in accuracy denominators.',
                  'Repeated seeds or instruction views are not additional independent programs.',
                  'Holm correction covers all preregistered primary dataset/model/method contrasts in this report.',
                  'Success-conditioned latency is descriptive and is not unconditional acceleration.']}
    for dataset in sorted({t['dataset'] for t in tasks}):
        selected = [t for t in tasks if t['dataset'] == dataset]
        for model in models:
            for method in methods:
                if method == baseline:
                    continue
                pairs = [(rows[t['task_id'], model, method, seed], rows[t['task_id'], model, baseline, seed])
                         for t in selected for seed in seeds]
                groups = [a['group_id'] for a, b in pairs]
                first, second = [[_outcome(pair[i], metric) for pair in pairs] for i in (0, 1)]
                deltas = [int(a) - int(b) for a, b in zip(first, second)]
                counts = {'method_only': sum(a and not b for a, b in zip(first, second)),
                          'baseline_only': sum(b and not a for a, b in zip(first, second)),
                          'both': sum(a and b for a, b in zip(first, second)),
                          'neither': sum(not a and not b for a, b in zip(first, second))}
                difference = paired_program_bootstrap(deltas, groups)
                permutation = paired_permutation(deltas, groups)
                mcnemar = exact_mcnemar(counts['method_only'], counts['baseline_only']) if len(set(groups)) == len(groups) else None
                certified = [a for a, _ in pairs if a.get('certification_status') == 'CERTIFIED_MODEL_RELATIVE']
                tested = [a for a, _ in pairs if a.get('certification_status') == 'VERIFIED_TESTED']
                feasible = [a for a, _ in pairs if a.get('certification_status') == 'FEASIBLE_VERIFIED']
                accepted = certified + tested + feasible
                summary = {'dataset': dataset, 'model': model, 'method': method, 'baseline': baseline,
                           'primary_metric': metric, 'attempts': len(pairs), 'discordance': counts,
                           'method_passes': sum(first), 'baseline_passes': sum(second),
                           'method_program_mean': statistics.fmean(program_means(first, groups)),
                           'baseline_program_mean': statistics.fmean(program_means(second, groups)),
                           'paired_difference': difference, 'paired_permutation': permutation,
                           'mcnemar_exact_p': mcnemar,
                           'primary_test': 'exact McNemar' if mcnemar is not None else permutation['method'],
                           'primary_p_value': mcnemar if mcnemar is not None else permutation['p_value'],
                           'abstentions': sum(a.get('status') == 'abstained' for a, _ in pairs),
                           'certified_edits': len(certified),
                           'tested_edits': len(tested),
                           'feasible_verified_edits': len(feasible),
                           'accepted_verified_edits': len(accepted),
                           'success_conditional_on_accepted_verification': statistics.fmean(_outcome(a, metric) for a in accepted) if accepted else None,
                           'success_conditional_on_certified': statistics.fmean(_outcome(a, metric) for a in certified) if certified else None}
                times = [(a.get('end_to_end_seconds'), b.get('end_to_end_seconds')) for a, b in pairs]
                if all(type(x) in (int, float) and math.isfinite(x) and x > 0 for p in times for x in p):
                    logs = [math.log(a / b) for a, b in times]
                    matched = [math.log(a / b) for (a, b), x, y in zip(times, first, second) if x and y]
                    summary['timing'] = {'all_attempt_median_method_seconds': statistics.median(a for a, b in times),
                                         'all_attempt_median_baseline_seconds': statistics.median(b for a, b in times),
                                         'paired_log_time_ratio': paired_program_bootstrap(logs, groups),
                                         'paired_permutation_log_time': paired_permutation(logs, groups),
                                         'matched_success_pairs': len(matched),
                                         'matched_success_geometric_method_over_baseline': math.exp(statistics.fmean(matched)) if matched else None}
                else:
                    summary['timing'] = {'status': 'unavailable: missing or invalid end-to-end timings'}
                output['comparisons'].append(summary)
    adjusted = holm_adjust([c['primary_p_value'] for c in output['comparisons']])
    for row, p_value in zip(output['comparisons'], adjusted):
        row['primary_p_value_holm'] = p_value
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = analyze_grid([json.loads(line) for line in args.records.read_text().splitlines() if line.strip()],
                          json.loads(args.protocol.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
