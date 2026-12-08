import unittest
from unittest.mock import patch
from scopelock.pdg import extract_pdg
from scopelock.closure import (attribute_edit_seeds, compute_signature_adaptive_closure, build_dependency_model)
from scopelock.region_optimizer import certify_mandatory_closure, verify_region_certificate

class TypedDependencyTests(unittest.TestCase):
    def test_typed_call_data_control_interface_and_metadata(self):
        graph = extract_pdg('def producer(x):\n    return x > 0\n\ndef consumer(x):\n    if producer(x):\n        return 1\n    return 0\n', 'python')
        kinds = {e.kind for e in graph.edges if e.source == 'producer' and e.target == 'consumer'}
        self.assertTrue({'function_call', 'interface', 'data_flow', 'control'} <= kinds)
        self.assertTrue(all(e.provenance and e.activation_condition and e.edge_id for e in graph.edges))
        self.assertTrue(graph.complete_for_fragment)
        self.assertEqual(graph.digest(), extract_pdg(graph.source_text, 'python').digest())

    def test_shared_state_connects_writer_to_protected_reader(self):
        graph = extract_pdg('BALANCE = 10\n\ndef write_balance(x):\n    global BALANCE\n    BALANCE = x\n\ndef read_balance():\n    return BALANCE\n', 'python')
        self.assertIn('BALANCE', graph.units)
        self.assertTrue(any(e.kind == 'shared_state' and e.source == 'write_balance' and e.target == 'read_balance' for e in graph.edges))
        self.assertIn('read_balance', graph.reachable_from({'write_balance'}))

    def test_type_and_dynamic_class_limit_are_explicit(self):
        graph = extract_pdg('class Amount:\n    pass\n\ndef identity(x: Amount) -> Amount:\n    return x\n', 'python')
        self.assertTrue(any(e.kind == 'type' and e.source == 'Amount' and e.target == 'identity' for e in graph.edges))
        self.assertFalse(graph.complete_for_fragment)
        with self.assertRaisesRegex(ValueError, 'Unresolved'): build_dependency_model(graph, {'identity'})

    def test_unknown_call_and_reflection_fail_closed(self):
        for body in ['return missing(x)', 'return getattr(x, "value")', 'return x.update({"a":1})']:
            graph = extract_pdg('def fn(x):\n    ' + body + '\n', 'python')
            self.assertTrue(graph.unresolved_dependencies)
            result = compute_signature_adaptive_closure('Update fn', graph)
            self.assertEqual(result.status, 'ABSTAINED')
            self.assertEqual(result.closed_region, set())

    def test_builtin_calls_do_not_look_like_unbound_names(self):
        graph = extract_pdg('def fn(x):\n    return max(0, abs(int(x)))\n', 'python')
        self.assertFalse(graph.unresolved_dependencies)
        graph = extract_pdg('def fn(max, x):\n    return max(x)\n', 'python')
        self.assertFalse(graph.complete_for_fragment)

    def test_import_and_module_effects_are_not_silently_omitted(self):
        for prefix in ['import external_module\n', 'perform_side_effect()\n', 'if True:\n    print("side effect")\n']:
            graph = extract_pdg(prefix + 'def fn(x):\n    return x\n', 'python')
            self.assertFalse(graph.complete_for_fragment)

    def test_compiler_scope_validation_and_nested_scopes(self):
        for source in ['def f(x):\n    return x\n    nonlocal y\n',
                       'def helper(x):\n    return x\ndef f(x):\n    return helper(x)\n    global helper\n']:
            with self.assertRaises(SyntaxError): extract_pdg(source, 'python')
        graph = extract_pdg('STATE = 3\ndef f():\n    [STATE for STATE in range(3)]\n    return STATE\n', 'python')
        self.assertFalse(graph.complete_for_fragment)
        graph = extract_pdg('def f():\n    global NEW_STATE\n    NEW_STATE = 3\n', 'python')
        self.assertFalse(graph.complete_for_fragment)

    def test_defaults_and_unicode_spans(self):
        first = extract_pdg('def fn(x=1):\n    return "π"\n', 'python')
        second = extract_pdg('def fn(x=2):\n    return "π"\n', 'python')
        self.assertNotEqual(first.units['fn'].signature_repr, second.units['fn'].signature_repr)
        unit = first.units['fn']
        self.assertEqual(first.source_text[unit.start_char:unit.end_char], unit.source_text)
        with self.assertRaisesRegex(ValueError, 'same-line'):
            extract_pdg('a = 1; b = 2\n', 'python')

    def test_sql_lineage_and_external_inputs(self):
        source = "WITH subtotal AS (SELECT amount AS total FROM payments), report AS (SELECT subtotal.total AS value FROM subtotal) SELECT report.value AS value FROM report;"
        graph = extract_pdg(source, 'sql', {'external_relations': ['payments']})
        self.assertTrue(any(e.kind == 'sql_column_lineage' and e.source == 'subtotal' and e.target == 'report' for e in graph.edges))
        self.assertEqual(graph.reachable_from({'subtotal'}), {'subtotal', 'report', 'final_select'})
        self.assertTrue(graph.complete_for_fragment)
        self.assertFalse(extract_pdg(source, 'sql').complete_for_fragment)

    def test_sql_comments_quotes_cycles_and_wildcards(self):
        source = "WITH alpha AS (SELECT 'x ) '' y' AS value /* ) */) SELECT alpha.value AS value FROM alpha"
        graph = extract_pdg(source, 'sql')
        self.assertEqual(graph.units['alpha'].source_text, "alpha AS (SELECT 'x ) '' y' AS value /* ) */)")
        self.assertFalse(extract_pdg('WITH alpha AS (SELECT 1 AS x FROM alpha) SELECT alpha.x FROM alpha', 'sql').complete_for_fragment)
        self.assertFalse(extract_pdg('SELECT * FROM payments', 'sql', {'external_relations':['payments']}).complete_for_fragment)

    def test_infrastructure_bare_interpolation_and_depends_on(self):
        source = 'resource "terraform_data" "first" { input = 1 }\nresource "terraform_data" "second" {\n input = terraform_data.first.output\n depends_on = [terraform_data.first]\n}\n'
        graph = extract_pdg(source, 'iac')
        self.assertTrue(graph.complete_for_fragment)
        self.assertTrue(any(e.kind == 'infrastructure_resource' and e.source == 'terraform_data.first' and e.target == 'terraform_data.second' for e in graph.edges))
        changed = source.replace('terraform_data.first.output', '${missing.first.output}')
        self.assertFalse(extract_pdg(changed, 'iac').complete_for_fragment)

class ClosureTests(unittest.TestCase):
    def test_arbitrary_depth_without_recursion_and_disconnected_component(self):
        depth = 1100
        source = 'def node_0(x):\n    return x\n\n' + ''.join(f'def node_{i}(x):\n    return node_{i-1}(x)\n\n' for i in range(1, depth)) + 'def isolated(x):\n    return x\n'
        graph = extract_pdg(source, 'python')
        result = compute_signature_adaptive_closure('Add a parameter to node_0 and update callers.', graph, explicit_targets=['node_0'])
        self.assertEqual(len(result.closed_region), depth)
        self.assertNotIn('isolated', result.closed_region)
        self.assertEqual(len(graph.strongly_connected_components()), depth + 1)
        self.assertTrue(all(uid in result.reasons for uid in result.closed_region))

    def test_cycles_and_least_closure_certificate(self):
        graph = extract_pdg('def alpha(x):\n    return beta(x)\n\ndef beta(x):\n    return alpha(x)\n\ndef isolated(x):\n    return x\n', 'python')
        self.assertIn(('alpha','beta'), graph.strongly_connected_components())
        model = build_dependency_model(graph, {'alpha'})
        certificate = certify_mandatory_closure(model)
        self.assertEqual(certificate['selected_units'], ['alpha','beta'])
        self.assertTrue(verify_region_certificate(model, certificate)['valid'])

    def test_multiple_targets_and_preserve_clause(self):
        graph = extract_pdg('def alpha(x):\n    return x\n\ndef beta(x):\n    return x+1\n\ndef gamma(x):\n    return x+2\n', 'python')
        result = compute_signature_adaptive_closure('Update alpha and beta; preserve gamma.', graph)
        self.assertEqual(result.seed_units, {'alpha','beta'})
        self.assertNotIn('gamma', result.closed_region)
        result = compute_signature_adaptive_closure('Update alpha to call beta without modifying gamma.', graph)
        self.assertEqual(result.seed_units, {'alpha'})
        result = compute_signature_adaptive_closure('Preserve alpha.', graph)
        self.assertNotIn('alpha', result.seed_units)
        result = compute_signature_adaptive_closure('Preserve alpha.', graph, explicit_targets=['alpha'])
        self.assertEqual(result.status, 'ABSTAINED')

    def test_threshold_changes_ambiguity_and_explicit_targets_override(self):
        graph = extract_pdg('def alpha(x):\n    return x\n\ndef beta(x):\n    return x\n', 'python')
        with patch('scopelock.closure.score_prompt_to_units', return_value={'alpha':10.0,'beta':8.0}):
            self.assertIsNotNone(attribute_edit_seeds('Improve calculation',graph,.7)[4])
            self.assertEqual(attribute_edit_seeds('Improve calculation',graph,.9)[1], {'alpha'})
            self.assertEqual(attribute_edit_seeds('Improve calculation',graph,.7,['beta'])[1], {'beta'})
        with self.assertRaises(ValueError): attribute_edit_seeds('Edit',graph,0)

    def test_incorrect_probe_is_not_reported_as_necessity_proof(self):
        graph = extract_pdg('def alpha(x):\n    return x\n\ndef beta(x):\n    return alpha(x)\n\ndef gamma(x):\n    return beta(x)\n', 'python')
        result = compute_signature_adaptive_closure('Optimize alpha.', graph, draft_probes={'alpha':'incorrect prediction','beta':graph.units['beta'].signature_repr})
        self.assertEqual(result.closed_region, {'alpha','beta'})
        self.assertEqual(result.reasons['beta']['kind'], 'predicted_interface_dependency')
        self.assertIn('not proven', result.reasons['beta']['reason'])

if __name__ == '__main__': unittest.main()
