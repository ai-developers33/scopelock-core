import ast
import unittest
from scopelock.adaptive_closure import run_adaptive, FiniteRepairCatalog, catalog_scope_checker
from scopelock.counterexamples import Counterexample, ValidationOutcome
from scopelock.dependency_constraints import FiniteRepairModel

class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.model = FiniteRepairModel(('callee','caller','adapter'), ('callee',))

    def passed(self):
        return ValidationOutcome(True, structural_status='PROVED', interface_status='PROVED', semantic_status='TESTED')

    def failure(self, category='missing_argument', **kwargs):
        return ValidationOutcome(False, (Counterexample('ce1', category, 'new_interface', affected_units=('callee','caller'), **kwargs),),
                                 'PROVED', 'VIOLATED', 'UNKNOWN')

    def test_candidate_failure_retries_same_region(self):
        observed = []
        def generate(region, attempt, history): observed.append(region); return 'bad' if attempt == 1 else 'good'
        result = run_adaptive(self.model, generate, lambda candidate,region: self.passed() if candidate=='good' else self.failure())
        self.assertTrue(result.accepted)
        self.assertEqual(result.refinements,0)
        self.assertEqual(observed, [('callee',),('callee',)])
        self.assertEqual(result.validation.semantic_status,'TESTED')

    def test_repeated_candidate_stops(self):
        result = run_adaptive(self.model, lambda *a:'same', lambda *a:self.failure(), max_generations=20)
        self.assertEqual(result.status,'ABSTAINED')
        self.assertEqual(result.generation_attempts,2)
        self.assertIn('Repeated',result.abstention_reason)

    def test_candidate_permission_cycle_across_redundant_refinements(self):
        result=run_adaptive(self.model,lambda *a:'same',
            lambda *a:self.failure(scope_necessity='proven_model_obligation',obligation={
                'kind':'mandatory','constraint':{'id':'redundant','source':'callee','target':'callee'}}),
            check_scope_obligation=lambda *a:{'valid':True,'scope':'declared_finite_repair_model',
                'checker':'trusted_test_checker','evidence':{'obligation_is_self_implication':True}},max_generations=10)
        self.assertFalse(result.accepted)
        self.assertEqual(result.generation_attempts,2)
        self.assertIn('cycle',result.abstention_reason)

    def test_generator_errors_consume_finite_budget(self):
        def fail(*a): raise RuntimeError('model error')
        result = run_adaptive(self.model, fail, lambda *a:self.passed(), max_generations=3)
        self.assertFalse(result.accepted)
        self.assertEqual(result.generation_attempts,3)
        self.assertEqual(sum(e['event']=='generation_error' for e in result.history),3)

    def test_unchecked_necessity_claim_does_not_expand(self):
        obligation={'kind':'mandatory','constraint':{'id':'need-caller','source':'callee','target':'caller'}}
        result = run_adaptive(self.model, lambda r,a,h:str(a),
            lambda *a:self.failure(scope_necessity='proven_model_obligation',obligation=obligation),
            max_generations=2,check_scope_obligation=lambda *a:True)
        self.assertEqual(result.refinements,0)
        self.assertEqual(result.region,('callee',))

    def test_finite_catalog_counterexample_refines_to_cheaper_alternative(self):
        # A deliberately finite engineering repair DSL, parsed independently.
        bad='callee(1)'
        good_caller='caller(callee(1, 2))'
        good_adapter='adapter(callee(1, 2))'
        catalog=FiniteRepairCatalog('new_interface',(('bad',bad),('caller',good_caller),('adapter',good_adapter)),
                                    'Only these three declared repair alternatives are in this finite test model')
        def assess(artifact):
            tree=ast.parse(artifact,mode='eval')
            calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
            valid=all(len(n.args)==2 for n in calls if isinstance(n.func,ast.Name) and n.func.id=='callee')
            return {'satisfies_contract':valid,'required_units':sorted({n.func.id for n in calls})}
        obligation={'kind':'repair','constraint':{'id':'interface-repair','trigger_units':['callee'],'choices':[
            {'id':'update-caller','required_units':['caller']}, {'id':'compatible-adapter','required_units':['adapter']}],
            'provenance':'Declared finite repair catalog'}}
        cex=Counterexample('missing-arg','missing_argument','new_interface',('callee','caller'),('callee','caller'),
            evidence={'catalog_digest':catalog.catalog_digest},scope_necessity='proven_model_obligation',obligation=obligation)
        def validate(candidate,region):
            return self.passed() if assess(candidate)['satisfies_contract'] else ValidationOutcome(False,(cex,),'PROVED','VIOLATED','UNKNOWN')
        result=run_adaptive(self.model,lambda region,attempt,history:good_adapter if 'adapter' in region else bad,validate,
                            check_scope_obligation=catalog_scope_checker(catalog,assess))
        self.assertTrue(result.accepted)
        self.assertEqual(result.region,('adapter','callee'))
        self.assertEqual(result.refinements,1)
        self.assertEqual(result.generation_attempts,2)
        self.assertEqual(result.optimization_certificate['status'],'CERTIFIED_OPTIMAL')

    def test_valid_catalog_alternative_refutes_unnecessary_expansion(self):
        catalog=FiniteRepairCatalog('new_interface',(('preserve','preserve-compatible-interface'),), 'Single supported equivalent implementation')
        cex=Counterexample('bad','signature_incompatibility','new_interface',evidence={'catalog_digest':catalog.catalog_digest},
            scope_necessity='proven_model_obligation',obligation={'kind':'mandatory','constraint':{'id':'expand','source':'callee','target':'caller'}})
        checked=catalog_scope_checker(catalog,lambda c:{'satisfies_contract':True,'required_units':['callee']})(cex,self.model)
        self.assertFalse(checked['valid'])
        self.assertIn('refutes',checked['error'])

    def test_unknown_semantics_cannot_be_accepted(self):
        with self.assertRaises(ValueError):
            ValidationOutcome(True,structural_status='PROVED',interface_status='PROVED',semantic_status='UNKNOWN')

    def test_actual_changes_are_not_confused_with_edit_permissions(self):
        catalog=FiniteRepairCatalog('new_interface',(('small','small'),('large','large')), 'Two exhaustive repair choices')
        cex=Counterexample('necessity','missing_argument','new_interface', evidence={'catalog_digest':catalog.catalog_digest},
            scope_necessity='proven_model_obligation',obligation={'kind':'mandatory','constraint':{'id':'need-extra','source':'callee','target':'adapter'}})
        def assess(candidate):
            return {'satisfies_contract':True,'required_units':['caller'] if candidate=='small' else ['callee','adapter']}
        result=catalog_scope_checker(catalog,assess)(cex,self.model)
        self.assertFalse(result['valid'])
        self.assertEqual(result['evidence']['refuting_permission_region'],['callee','caller'])

    def test_zero_refinement_budget_is_respected(self):
        cex=self.failure(scope_necessity='proven_model_obligation',obligation={'kind':'mandatory','constraint':{'id':'expand','source':'callee','target':'caller'}})
        result=run_adaptive(self.model,lambda r,a,h:str(a),lambda *a:cex,max_generations=2,max_refinements=0,
            check_scope_obligation=lambda *a: {'valid':True,'scope':'declared_finite_repair_model','checker':'test','evidence':{'proof':'test'}})
        self.assertFalse(result.accepted)
        self.assertEqual(result.refinements,0)

if __name__ == '__main__': unittest.main()
