"""Ordinary-entry-point dependency and optimizer regression tests.

Only source parsing/compilation and finite numerical optimization occur. The
source strings are never executed as programs; no model/GPU calls are made.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'revised'))
from scopelock.pdg import extract_pdg, DependencyEdge, EdgeType, ActivationCondition
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.region_optimizer import solve_minimum_cost_region
from scopelock.semantic_cut import solve_relational_semantic_cut


def isolated_graph(count=3):
    return extract_pdg(''.join(f'def node_{i}(x):\n    return x + {i}\n\n' for i in range(count)), 'python')


class GraphFixTests(unittest.TestCase):
    def test_deep_chain_extracts_and_propagates_without_recursion(self):
        source='def node_0(x):\n    return x\n\n'+''.join(
            f'def node_{i}(x):\n    return node_{i-1}(x)\n\n' for i in range(1,1100))
        graph=extract_pdg(source,'python')
        result=compute_signature_adaptive_closure('Add a parameter to node_0.',graph,
            transitive_cascade_when_unprobed=True)
        self.assertEqual(len(graph.units),1100)
        self.assertEqual(result.closed_region,set(graph.units))
        self.assertFalse(result.abstained)
        self.assertEqual(len(result.inclusion_reasons['node_1099'].witness_path),1099)

    def test_cycles_terminate_and_disconnected_units_remain_frozen(self):
        graph=extract_pdg('def alpha(x):\n return beta(x)\ndef beta(x):\n return alpha(x)\ndef gamma(x):\n return x\n','python')
        result=compute_signature_adaptive_closure('Add a parameter to alpha.',graph,
            transitive_cascade_when_unprobed=True)
        self.assertEqual(result.closed_region,{'alpha','beta'})
        self.assertLess(result.fixed_point_iterations,8)
        self.assertIn('gamma',result.frozen_units)

    def test_unconditional_obligations_process_new_non_signature_units(self):
        graph=isolated_graph(4)
        graph.edges=[DependencyEdge(f'node_{a}',f'node_{b}',EdgeType.DATA_FLOW,'declared unconditional obligation',ActivationCondition.ALWAYS)
                     for a,b in [(0,1),(1,2),(2,1)]]
        result=compute_signature_adaptive_closure('Optimize node_0.',graph)
        self.assertEqual(result.closed_region,{'node_0','node_1','node_2'})
        region,_,evidence=solve_minimum_cost_region(graph,{'node_0'},set(),'Optimize node_0.',allow_level_b_alternatives=False)
        self.assertEqual(region,result.closed_region)
        self.assertEqual(evidence.witness_paths['node_2'],list(result.inclusion_reasons['node_2'].witness_path))

    def test_optional_edges_do_not_become_mandatory_via_cycle_annotations(self):
        graph=extract_pdg('def alpha(x):\n return beta(x)\ndef beta(x):\n return alpha(x)\n','python')
        graph.edges=[replace(edge,is_mandatory_on_activation=False) for edge in graph.edges]
        result=compute_signature_adaptive_closure('Add a parameter to alpha.',graph)
        self.assertEqual(result.closed_region,{'alpha'})

    def test_unchanged_intermediate_signature_does_not_trigger_next_conditional_edge(self):
        graph=extract_pdg('def alpha(x):\n return x\ndef beta(x):\n return alpha(x)\ndef gamma(x):\n return beta(x)\n','python')
        result=compute_signature_adaptive_closure('Add a parameter to alpha.',graph,
            draft_probes={'beta':graph.units['beta'].signature_repr})
        self.assertEqual(result.closed_region,{'alpha','beta'})

    def test_multiple_explicit_targets_and_protected_mentions(self):
        graph=isolated_graph()
        result=compute_signature_adaptive_closure('Modify node_0 and also node_2. Keep node_1 unchanged.',graph)
        self.assertEqual(result.seed_units,{'node_0','node_2'})
        region,_,evidence=solve_minimum_cost_region(graph,result.seed_units,set(),'Modify node_0 and node_2.',explicit_protected_sinks={'node_1'})
        self.assertTrue(result.seed_units<=region)
        self.assertEqual(set(evidence.mandatory_seeds),result.seed_units)

    def test_mandatory_sql_seed_is_never_silently_redirected(self):
        source='WITH source_orders AS (SELECT amount FROM orders), target_ledger AS (SELECT amount FROM source_orders), protected_audit AS (SELECT COUNT(*) AS n FROM source_orders) SELECT amount FROM target_ledger;'
        graph=extract_pdg(source,'sql');seeds={'source_orders','target_ledger'}
        region,_,evidence=solve_minimum_cost_region(graph,seeds,set(),'Modify source_orders and target_ledger. Keep protected_audit unchanged.')
        self.assertFalse(evidence.is_feasible)
        self.assertEqual(region,set())
        self.assertEqual(set(evidence.mandatory_seeds),seeds)
        self.assertEqual({tuple(c) for c in evidence.disjunctive_seed_clauses},{(s,) for s in seeds})

    def test_unknown_activation_propagates_and_abstains(self):
        graph=isolated_graph(2)
        graph.edges=[DependencyEdge('node_0','node_1',EdgeType.DATA_FLOW,'unresolved effect',ActivationCondition.CONSERVATIVE_UNKNOWN)]
        result=compute_signature_adaptive_closure('Optimize node_0.',graph)
        self.assertEqual(result.closed_region,{'node_0','node_1'})
        self.assertTrue(result.abstained)

    def test_mutation_aliases_and_scope_syntax_fail_closed(self):
        graph=extract_pdg('values=[2,1]\ndef target(x):\n values.sort()\n return x\ndef observer():\n return values[0]\n','python')
        self.assertIn('values',graph.units['target'].effects.writes_globals)
        self.assertFalse(graph.units['target'].effects.is_pure_and_resolved)
        self.assertTrue(compute_signature_adaptive_closure('Optimize target.',graph).abstained)
        with self.assertRaises(SyntaxError):
            extract_pdg('def target(x):\n return x\n nonlocal missing\n','python')

    def test_timeout_is_unknown_in_optimizer_and_public_wrapper(self):
        timeout=SimpleNamespace(success=False,x=None,status=1,message='Time limit reached')
        with patch('scopelock.region_optimizer.milp',return_value=timeout):
            _,_,evidence=solve_minimum_cost_region(isolated_graph(2),{'node_0'},set(),'Modify node_0.')
            wrapped=solve_relational_semantic_cut(isolated_graph(2),{'node_0'},'Modify node_0.')
        self.assertEqual(evidence.certification_status,'UNKNOWN_SOLVER')
        self.assertFalse(evidence.is_feasible)
        self.assertEqual(evidence.solver_status,1)
        self.assertIn('Time limit',evidence.solver_message)
        self.assertEqual(wrapped.status,'UNKNOWN_SOLVER')
        self.assertFalse(wrapped.is_feasible)

    def test_invalid_solver_assignment_is_not_accepted(self):
        invalid=SimpleNamespace(success=True,x=np.zeros(8),status=0,message='invalid mocked success',mip_dual_bound=0)
        with patch('scopelock.region_optimizer.milp',return_value=invalid):
            _,_,evidence=solve_minimum_cost_region(isolated_graph(2),{'node_0'},set(),'Modify node_0.')
        self.assertEqual(evidence.certification_status,'UNKNOWN_SOLVER')
        self.assertFalse(evidence.is_feasible)

    def test_large_solver_solution_is_feasible_without_independent_proof(self):
        _,_,small=solve_minimum_cost_region(isolated_graph(3),{'node_0'},set(),'Modify node_0.')
        _,_,large=solve_minimum_cost_region(isolated_graph(13),{'node_0'},set(),'Modify node_0.')
        self.assertEqual(small.certification_status,'CERTIFIED_OPTIMAL')
        self.assertIsNotNone(small.exhaustive_feasible_count)
        self.assertEqual(large.certification_status,'FEASIBLE')
        self.assertIsNone(large.exhaustive_feasible_count)
        definition=large.to_dict()['objective_definition']
        self.assertFalse(definition['semantic_optimality_claim'])
        self.assertIn('not_measured',definition['boundary_measure'])

    def test_graph_digest_and_signature_bind_defaults_and_effects(self):
        original=extract_pdg('def target(x=1):\n return x\n','python')
        defaults=extract_pdg('def target(x=2):\n return x\n','python')
        body=extract_pdg('def target(x=1):\n return x+1\n','python')
        self.assertNotEqual(original.units['target'].signature_repr,defaults.units['target'].signature_repr)
        self.assertNotEqual(original.graph_digest(),body.graph_digest())

    def test_empty_finite_model_has_empty_optimum(self):
        graph=extract_pdg('','python')
        region,_,evidence=solve_minimum_cost_region(graph,set(),set(),'')
        self.assertEqual(region,set())
        self.assertTrue(evidence.is_feasible)
        self.assertEqual(evidence.achieved_cost,0)

if __name__=='__main__':unittest.main()
