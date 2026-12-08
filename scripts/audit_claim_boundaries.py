"""Executable counterexamples separating byte preservation from semantic guarantees."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.automaton import assemble_spliced_artifact, compile_splice_plan
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.experiments.common import code_identity, write_json
from scopelock.pdg import extract_pdg


def audit():
    source = ('state = {"value": 1}\n\n'
              'def update_state():\n    state["value"] = 2\n\n'
              'def read_state():\n    return state["value"]\n')
    graph = extract_pdg(source, 'python')
    region = compute_signature_adaptive_closure('Set update_state to store the value 3.', graph).closed_region
    plan = compile_splice_plan(graph, region)
    edited, valid = assemble_spliced_artifact(plan, {0: 'def update_state():\n    state["value"] = 3\n'})
    before, after = {}, {}
    exec(source, before); exec(edited, after)
    before['update_state'](); after['update_state']()
    observed = before['read_state'](), after['read_state']()
    frozen_same = extract_pdg(edited, 'python').units['read_state'].source_text == graph.units['read_state'].source_text
    outside_reach = 'read_state' not in graph.reachable_from(region)
    assert frozen_same and outside_reach and observed == (2, 3)
    reference_source = 'def alpha(x):\n    return x\n\ndef name_label():\n    return alpha.__name__\n'
    reference_graph = extract_pdg(reference_source, 'python')
    reference_closure = compute_signature_adaptive_closure('Add required parameter y to alpha and return x + y.', reference_graph).closed_region
    smaller_plan = compile_splice_plan(reference_graph, {'alpha'})
    smaller_candidate, _ = assemble_spliced_artifact(smaller_plan, {0: 'def alpha(x, y):\n    return x + y\n'})
    ns = {}; exec(smaller_candidate, ns)
    assert reference_closure == {'alpha', 'name_label'} and ns['alpha'](2, 3) == 5 and ns['name_label']() == 'alpha'
    return {'evidence_kind': 'deterministic_claim_counterexample',
            'source': code_identity(Path(__file__).resolve().parents[1]),
            'cases': [{'name': 'shared_mutable_global_state', 'original_source': source,
                       'candidate': edited, 'selected_units': sorted(region),
                       'reported_dependents': {u: sorted(graph.dependents_of(u)) for u in graph.unit_order},
                       'boundary_validity': valid, 'read_state_outside_reported_reach': outside_reach,
                       'read_state_bytes_preserved': frozen_same,
                       'observation_before': observed[0], 'observation_after': observed[1],
                       'relation_to_manuscript': 'Outside Theorem 1 explicit no-unmodeled-mutable-state assumption; an applicability limit, not a disproof of that conditional theorem.',
                       'conclusion': 'Copying a function verbatim does not preserve its behavior when edited code changes shared mutable state omitted from this dependency graph.'},
                      {'name': 'reference_without_signature_use', 'original_source': reference_source,
                       'instruction': 'Add required parameter y to alpha and return x + y.',
                       'computed_closed_region': sorted(reference_closure), 'sufficient_edited_region': ['alpha'],
                       'candidate': smaller_candidate, 'alpha_result': ns['alpha'](2, 3),
                       'unchanged_consumer_result': ns['name_label'](),
                       'conclusion': 'A generic AST Load edge need not be an incompatible call-site dependency. Least-fixed-point minimality under the chosen operator does not establish globally minimal required edits.'}],
            'supported_guarantee': 'Frozen source spans are copied byte-for-byte by deterministic splicing.',
            'conditional_theory_requirement': 'A semantic non-interference theorem additionally needs a sound dependency model, state/alias assumptions, and an explicit observation model.',
            'not_model_accuracy': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('results/validation/claim_boundaries.json'))
    args = parser.parse_args()
    result = audit(); write_json(args.out, result)
    print(json.dumps(result, indent=2))
