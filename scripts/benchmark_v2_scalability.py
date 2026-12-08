"""Measure actual graph/closure/certificate overhead on synthetic scale controls.

These runs measure engineering overhead only. They are neither live LLM results
nor evidence of industrial deployment. Every timing is recorded, not simulated.
"""
import argparse
import io
import json
import platform
import random
import sys
import time
import tokenize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.pdg import extract_pdg
from scopelock.closure import build_dependency_model
from scopelock.dependency_constraints import FiniteRepairModel, MandatoryObligation, RepairChoice, RepairObligation
from scopelock.region_optimizer import certify_mandatory_closure, optimize_region, verify_region_certificate
from scopelock.experiments.common import code_identity, digest, write_json


def chain_source(lines):
    units = lines // 5
    return ''.join(f'def f{i}(x):\n    y = '+('x' if i == 0 else f'f{i-1}(x)')+'\n    return y + 1\n\n\n'
                   for i in range(units))


def timed(fn):
    started = time.perf_counter(); result = fn()
    return result, time.perf_counter() - started


def run(out, repeats=3):
    root = Path(__file__).resolve().parents[1]
    identity = code_identity(root)
    results = {'evidence_kind': 'executed_synthetic_mechanism_controls', 'source': identity,
               'environment': {'python': platform.python_version(), 'platform': platform.platform()},
               'timing_repeats': repeats, 'graph_scaling': [], 'density_scaling': [], 'alternative_scaling': [],
               'limitations': ['Not LLM inference or industrial validation.',
                              'Chain graphs are generated controls, not independent public tasks.',
                              'Closure witnesses can have quadratic output size on chains.',
                              'Larger solver witnesses are labeled feasible, not independently certified optimal.']}
    for lines in (100, 500, 1000, 5000, 10000):
        source = chain_source(lines)
        for repeat in range(repeats):
            graph, parse_time = timed(lambda: extract_pdg(source, 'python'))
            components, scc_time = timed(graph.strongly_connected_components)
            model, model_time = timed(lambda: build_dependency_model(graph, {'f0'}))
            cert, closure_time = timed(lambda: certify_mandatory_closure(model))
            checked, verify_time = timed(lambda: verify_region_certificate(model, cert))
            assert checked['valid'] and len(cert['selected_units']) == len(graph.units)
            results['graph_scaling'].append({'lines': len(source.splitlines()), 'source_bytes': len(source.encode()),
                'source_sha256': digest(source), 'repeat': repeat, 'units': len(graph.units), 'edges': len(graph.edges),
                'unresolved_dependencies': len(graph.unresolved_dependencies), 'scc_count': len(components),
                'parse_seconds': parse_time, 'scc_seconds': scc_time, 'model_seconds': model_time,
                'closure_certificate_seconds': closure_time, 'verification_seconds': verify_time,
                'certificate_bytes': len(json.dumps(cert).encode()), 'valid': checked['valid']})
            write_json(out, results)
            print('graph', lines, repeat, round(parse_time + closure_time + verify_time, 4), flush=True)
    # Abstract finite dependency models isolate density from parsing and source
    # length. They are explicitly not extra executable engineering programs.
    for probability in (0.0, .02, .1, .3, .8):
        units = tuple(f'u{i:03d}' for i in range(100))
        rng = random.Random(20261207)
        edges = tuple(MandatoryObligation(f'e{i}_{j}', units[i], units[j],
                                         provenance='seeded synthetic directed dependency')
                      for i in range(100) for j in range(100)
                      if i != j and rng.random() < probability)
        model = FiniteRepairModel(units, ('u000',), mandatory=edges)
        for repeat in range(repeats):
            cert, elapsed = timed(lambda: certify_mandatory_closure(model))
            checked, verify_time = timed(lambda: verify_region_certificate(model, cert))
            assert checked['valid']
            results['density_scaling'].append({'units': 100, 'edge_probability': probability,
                'actual_edges': len(edges), 'model_digest': model.model_digest,
                'random_seed': 20261207, 'repeat': repeat, 'selected_units': len(cert['selected_units']),
                'closure_certificate_seconds': elapsed, 'verification_seconds': verify_time,
                'certificate_bytes': len(json.dumps(cert).encode()), 'valid': checked['valid']})
            write_json(out, results)
    for size in (8, 12, 16, 24, 100):
        units = tuple(['seed'] + [f'u{i:03d}' for i in range(size - 1)])
        obligations = tuple(RepairObligation(f'choice{i}', ('seed',), (
            RepairChoice('adapter', (units[i],)), RepairChoice('consumer', (units[i+1],))))
            for i in range(1, size - 1, 2))
        model = FiniteRepairModel(units, ('seed',), repairs=obligations)
        for repeat in range(repeats):
            optimized, optimize_time = timed(lambda: optimize_region(model, enumeration_limit=16, solver_timeout_ms=5000))
            checked, verify_time = timed(lambda: verify_region_certificate(model, optimized.certificate))
            assert checked['valid']
            results['alternative_scaling'].append({'units': size, 'repair_obligations': len(obligations),
                'model_digest': model.model_digest, 'repeat': repeat, 'status': optimized.status,
                'cost': optimized.cost, 'optimization_seconds': optimize_time, 'verification_seconds': verify_time,
                'certificate': optimized.certificate})
            write_json(out, results)
            print('alternatives', size, repeat, optimized.status, round(optimize_time, 4), flush=True)
    final = code_identity(root)
    if final['source_sha256'] != identity['source_sha256']:
        raise RuntimeError('Source changed during measurement; this intermediate run is invalid and must be rerun')
    results['complete'] = True
    write_json(out, results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/v2_controls/scalability.json'))
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1: p.error('repeats must be positive')
    run(args.out, args.repeats)
