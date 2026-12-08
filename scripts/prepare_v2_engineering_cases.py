"""Prepare three declared, synthetic engineering controls without model-visible gold.

These mechanism controls are development data. They are not additional public
benchmark samples or industrial deployments. References stay in evaluators.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock.pdg import extract_pdg
from scopelock.closure import build_dependency_model
from scopelock.dependency_constraints import RepairChoice, RepairObligation
from scopelock.experiments.common import digest, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def prepare(out):
    payment = json.loads((ROOT/'examples/v2/payment_api/case.json').read_text())
    before = (ROOT/'examples/v2/payment_api/original.py').read_text()
    after = (ROOT/'examples/v2/payment_api/reference.py').read_text()
    cases = [{'id': 'payment_optional_fee', 'domain': 'python', 'original': before, 'reference': after,
              'instruction': payment['instruction'], 'seeds': ['price'], 'contracts': payment['contracts'],
              'context': {}, 'compatibility_pair': ('price', 'quote'),
              'repair_contracts': ['quote_stable', 'price_extended'],
              'constraints': {'price': {'constraints': {'python_header': 'def price(amount, fee=5):\n',
                                                        'allowed_call_signatures': {}}, 'grammar_only': False}}}]
    sql = ('WITH sales AS (SELECT amount AS gross FROM orders),\n'
           'audit AS (SELECT id AS id FROM audit_log)\n'
           'SELECT gross AS total FROM sales;\n')
    setup = 'CREATE TABLE orders(amount INTEGER); INSERT INTO orders VALUES (4),(9); CREATE TABLE audit_log(id INTEGER); INSERT INTO audit_log VALUES (7),(8);'
    cases.append({'id': 'sql_sales_adjustment', 'domain': 'sql', 'original': sql,
                  'reference': sql.replace('amount AS gross', 'amount * 2 AS gross'),
                  'instruction': 'In sales, multiply amount by 2 while keeping the gross output column. Keep audit unchanged and retain the final total output column.',
                  'seeds': ['sales'], 'context': {'external_relations': ['orders', 'audit_log']},
                  'compatibility_pair': ('sales', 'final_select'), 'repair_contracts': ['query_target', 'query_schema'],
                  'constraints': {'sales': {'constraints': {'sql_output_columns': ['gross']}, 'grammar_only': False}},
                  'contracts': [{'id': 'audit_stable', 'kind': 'sql_equivalence', 'role': 'preservation', 'unit': 'audit',
                                 'fixtures': [{'setup': setup}], 'ordered': False},
                                {'id': 'query_target', 'kind': 'sql_examples', 'role': 'target', 'ordered': False,
                                 'fixtures': [{'setup': setup, 'expected_rows': [[8], [18]], 'expected_columns': ['total']}]},
                                {'id': 'query_schema', 'kind': 'sql_schema', 'role': 'repair', 'columns': ['total'], 'fixtures': [{'setup': setup}]}]})
    iac = ('resource "terraform_data" "service" {\n  input = 80\n}\n\n'
           'resource "terraform_data" "audit" {\n  input = 90\n}\n')
    cases.append({'id': 'terraform_service_input', 'domain': 'iac', 'original': iac,
                  'reference': iac.replace('input = 80', 'input = 443'),
                  'instruction': 'Change the service resource input from 80 to 443. Preserve the audit resource input at 90.',
                  'seeds': ['terraform_data.service'], 'context': {},
                  'constraints': {'terraform_data.service': {'constraints': {'allowed_resource_references': [], 'allowed_attribute_keys': ['input']}, 'grammar_only': False}},
                  'contracts': [{'id': 'audit_stable', 'kind': 'iac_invariant', 'role': 'preservation',
                                 'path': ['resource', 1, 'terraform_data', 'audit', 'input']},
                                {'id': 'service_target', 'kind': 'iac_expected', 'role': 'target',
                                 'path': ['resource', 0, 'terraform_data', 'service', 'input'], 'expected': 443}]})
    tasks, specs, evaluators = [], {}, {}
    for case in cases:
        graph = extract_pdg(case['original'], case['domain'], context=case['context'])
        model = build_dependency_model(graph, case['seeds'])
        if 'compatibility_pair' in case:
            source, consumer = case['compatibility_pair']
            model = replace(model, mandatory=tuple(e for e in model.mandatory if (e.source, e.target) != (source, consumer)),
                            repairs=(RepairObligation('declared_compatibility_alternative', (source,), (
                                RepairChoice('compatible_interface', (source,), contract_ids=tuple(case['repair_contracts'])),
                                RepairChoice('update_consumer', (source, consumer), contract_ids=tuple(case['repair_contracts'])))),),
                            assumptions=model.assumptions + ('External specification permits keeping the consumer frozen only if the named realization contracts pass.',))
        spec = {'schema': 'scopelock.specification.v2', 'domain': case['domain'], 'objective': 'units',
                'contracts': case['contracts'], 'mandatory_seeds': case['seeds'], 'region_model': model.to_dict(),
                'graph_context': case['context'], 'dependency_conditions': {}, 'decoding_constraints': case['constraints'],
                'metadata': {'case_id': case['id'], 'provenance': 'original synthetic engineering control',
                             'not_claimed': 'industrial deployment, universal semantic preservation, or public benchmark performance'}}
        specs[case['id']] = spec
        evaluators[case['id']] = {'kind': 'v2_declared_contracts', 'contracts': [c for c in case['contracts'] if c['role'] == 'target'],
                                 'reference_source': case['reference'], 'original_source': case['original']}
        tasks.append({'task_id': case['id'], 'dataset': 'v2_engineering_development', 'group_id': case['id'],
                      'domain': case['domain'], 'original_source': case['original'], 'instruction': case['instruction'],
                      'split': 'development', 'eligible': True, 'main_campaign_eligible': False,
                      'provenance_kind': 'synthetic', 'spec_ref': case['id'], 'oracle_ref': case['id'],
                      'public_decoding_constraints': case['constraints']})
    write_jsonl(out/'tasks.jsonl', tasks)
    write_json(out/'specs.json', specs)
    write_json(out/'evaluators.json', evaluators)
    write_json(out/'manifest.json', {'unique_tasks': len(tasks), 'groups': len({t['group_id'] for t in tasks}),
                                    'evidence_kind': 'prepared_synthetic_development_controls',
                                    'tasks_digest': digest(tasks), 'gold_visibility': 'evaluator only; never model view',
                                    'note': 'Three small mechanism demonstrations; not independent public benchmark evaluation.'})
    print('Prepared', len(tasks), 'development mechanism controls')


if __name__ == '__main__':
    prepare(ROOT/'data/v2_engineering')
