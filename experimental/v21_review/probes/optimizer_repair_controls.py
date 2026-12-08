"""Independent, safe ScopeLock V2.1 optimizer/dependency audit.

Only imports trusted submitted implementation, parses literal source with AST,
solves finite numerical models, and constructs reports. Does not execute model
outputs, candidate programs, sandbox exploits, or any GPU inference.
"""
from __future__ import annotations
import ast, hashlib, importlib.metadata, itertools, json, math, random, re, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[1]
SOURCE=BASE/'revised'
sys.path.insert(0,str(SOURCE))
from scopelock.pdg import (extract_pdg, ProgramDependenceGraph, ArtifactUnit, DependencyEdge,
                           UnitEffectSummary, EdgeType, ActivationCondition)
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.region_optimizer import CostObjective, RepairStrategy, solve_minimum_cost_region
from scopelock.adaptive_closure import diagnose_counterexample
from scopelock.semantic_contracts import ThreeLevelVerificationReport, VerificationOutcome
from scopelock.semantic_cut import run_exhaustive_small_instance_optimization_comparison


def source_hashes():
    return {str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SOURCE.rglob('*.py'))}


def abstract_graph(n, edge_specs, domain='python'):
    """Explicit finite graph fixtures, not inferred real-program correctness."""
    names=[f'unit_{i:02}' for i in range(n)]
    units={}
    cursor=0
    for i,name in enumerate(names):
        text=f'def {name}(value):\n    return value + {i+1}\n'
        units[name]=ArtifactUnit(unit_id=name,domain=domain,unit_kind='function',start_char=cursor,
            end_char=cursor+len(text),source_text=text,signature_repr=f'{name}(value)',return_type_repr='',
            param_names=('value',),required_arity=1,default_arity=0,exported_symbols=(name,),referenced_symbols=(),
            token_estimate=len(re.findall(r'\w+|[^\s\w]',text)),risk_weight=1.0+i/4,effects=UnitEffectSummary())
        cursor+=len(text)
    edges=[DependencyEdge(names[a],names[b],kind,'independent audit finite-graph edge',activation)
           for a,b,kind,activation in edge_specs]
    return ProgramDependenceGraph(domain,''.join(u.source_text for u in units.values()),units,names,edges=edges)


def independent_costs(g,objective):
    """Independent expression of the submitted augmented numerical objective.
    Uses no cost helper, compatibility builder, or exhaustive-search code under audit.
    """
    pairs={(e.source,e.target) for e in g.edges if e.source!=e.target and e.edge_type!=EdgeType.TRANSITIVE}
    interface_types={EdgeType.INTERFACE_SIGNATURE,EdgeType.FUNCTION_CALL,EdgeType.SQL_COLUMN_LINEAGE,
        EdgeType.IAC_RESOURCE_DEP,EdgeType.TYPE_ANNOTATION,EdgeType.UNKNOWN_UNRESOLVED}
    dependents={u:{e.target for e in g.edges if e.source==u and e.target!=u and e.edge_type in interface_types} for u in g.units}
    unit,sigma,rho={},{},{}
    for idx,u in enumerate(g.unit_order):
        obj=g.units[u]; src=obj.source_text; header=src.splitlines()[0]
        htok=max(1,len(re.findall(r'\w+|[^\s\w]',header))); total=max(1,obj.token_estimate)
        if objective==CostObjective.UNIT_COUNT: base=1.0
        elif objective==CostObjective.SOURCE_TOKENS: base=float(total)
        elif objective==CostObjective.SOURCE_BYTES: base=float(max(1,len(src.encode())))
        elif objective==CostObjective.RISK_WEIGHTED: base=float(obj.risk_weight)*max(1.0,total/25.0)
        else:
            reached={u};todo=[u]
            while todo:
                here=todo.pop()
                for a,b in pairs:
                    if a==here and b not in reached: reached.add(b);todo.append(b)
            base=1+1.5*(len(reached)-1)+.5*sum(e.target==u and e.edge_type!=EdgeType.TRANSITIVE for e in g.edges)
        unit[u]=round(base+1e-5*(idx+1)/max(1,len(g.unit_order)),8)
        if objective==CostObjective.SOURCE_TOKENS: sigma[u]=float(htok)
        elif objective==CostObjective.SOURCE_BYTES: sigma[u]=float(max(1,len(header.encode())))
        elif objective==CostObjective.UNIT_COUNT: sigma[u]=round(min(.95,htok/float(total+htok)),8)
        elif objective==CostObjective.RISK_WEIGHTED: sigma[u]=round(obj.risk_weight*htok/25,8)
        else: sigma[u]=round(htok/float(total+htok),8)
    for u,v in pairs:
        short=u.split(':')[-1].split('.')[-1]
        matches=re.findall(r'\b'+re.escape(short)+r'\b(?:\s*\([^)]*\))?',g.units[v].source_text)
        ref=' '.join(matches) if matches else short
        ntok=max(1,len(re.findall(r'\w+|[^\s\w]',ref)))
        fan=max(2,len(dependents[u])+1)
        if objective==CostObjective.SOURCE_TOKENS: cost=ntok/fan
        elif objective==CostObjective.SOURCE_BYTES: cost=len(ref.encode())/fan
        else: cost=ntok/(max(1,g.units[v].token_estimate)*fan)
        rho[u,v]=round(float(cost),8)
    return unit,sigma,rho,pairs


def independent_enum(g,seeds,mutating,protected,objective):
    unit,sigma,rho,pairs=independent_costs(g,objective)
    # Mode 0=frozen,1=preserve,2=adapter,3=propagate. No modeled graph has
    # aliased calls; source is not executed and no lexical disjunction is used.
    best=math.inf;best_states=[];count=0
    unknown_pairs={(e.source,e.target) for e in g.edges if e.edge_type in {EdgeType.UNKNOWN_UNRESOLVED,EdgeType.SHARED_STATE}}
    forced_producers={u for u,v in unknown_pairs}
    for modes in itertools.product(range(4),repeat=len(g.unit_order)):
        mode=dict(zip(g.unit_order,modes)); region={u for u in mode if mode[u]}
        if not seeds<=region or region&protected: continue
        if any(mode[u] not in {0,3} for u in forced_producers): continue
        if any(mode[u] not in {0,2,3} for u in mutating): continue
        if any(mode[u]==3 and not mode[v] for u,v in pairs): continue
        if any(mode[u] and not mode[v] for u,v in unknown_pairs): continue
        # All actual diamond inequalities are implied by the propagation rule.
        value=sum(unit[u] for u in region)+sum(sigma[u] for u in region if mode[u]==2)
        value+=sum(cost for (u,v),cost in rho.items() if u in region and v not in region)
        count+=1
        if value<best-1e-7: best=value;best_states=[sorted(region)]
        elif abs(value-best)<1e-7: best_states.append(sorted(region))
    return best,count,best_states


def main():
    before=source_hashes(); findings={}
    def run(name,fn):
        try: findings[name]=fn()
        except Exception as exc: findings[name]={'probe_error':type(exc).__name__,'message':str(exc)}
    def closure_conditions():
        rows=[]
        for activation in [ActivationCondition.ALWAYS,ActivationCondition.CONSERVATIVE_UNKNOWN,ActivationCondition.ON_STATE_MUTATION]:
            graph=abstract_graph(2,[(0,1,EdgeType.DATA_FLOW,activation)])
            if activation==ActivationCondition.ON_STATE_MUTATION:
                from dataclasses import replace
                graph.units['unit_00']=replace(graph.units['unit_00'],unit_kind='module_state')
            got=compute_signature_adaptive_closure('Optimize unit_00.',graph)
            rows.append({'activation':activation.value,'closed_region':sorted(got.closed_region),
                'mandatory_consumer_omitted':'unit_01' not in got.closed_region,'abstained':got.abstained})
        graph=abstract_graph(2,[(0,1,EdgeType.INTERFACE_SIGNATURE,ActivationCondition.ON_SIGNATURE_CHANGE)])
        from dataclasses import replace
        graph.edges[0]=replace(graph.edges[0],is_mandatory_on_activation=False)
        got=compute_signature_adaptive_closure('Add a parameter to unit_00.',graph)
        return {'conditional_gate_rows':rows,'optional_edge_followed':sorted(got.closed_region),'lines':['closure.py:183-202','closure.py:359-367']}
    run('closure_activation',closure_conditions)
    def depth_probe():
        source='def f0(x):\n    return x\n\n'+''.join(f'def f{i}(x):\n    return f{i-1}(x)\n\n' for i in range(1,1100))
        try:
            graph=extract_pdg(source,'python');return {'units':len(graph.units),'outcome':'completed'}
        except Exception as exc: return {'requested_units':1100,'outcome':type(exc).__name__,'message':str(exc),'lines':['pdg.py:236-269']}
    run('deep_chain',depth_probe)
    def diamond_probe():
        allowed=[];excluded=[]
        for left_adapter,right_propagates,join_editable in itertools.product((0,1),repeat=3):
            if right_propagates>join_editable:continue
            row=[left_adapter,right_propagates,join_editable]
            allowed.append(row)
            if left_adapter+right_propagates-join_editable>1:excluded.append(row)
        return {'base_feasible_boolean_assignments':allowed,'additional_assignments_excluded_by_diamond':excluded,
            'conclusion':'Every generated diamond inequality is redundant given one existing propagate implication.',
            'lines':['region_optimizer.py:328-329','region_optimizer.py:354-369','region_optimizer.py:601-618']}
    run('diamond_redundancy',diamond_probe)
    def exhaustive_probe():
        rng=random.Random(20261207);rows=[]
        for case in range(24):
            n=3+case%3
            edge_specs=[]
            for a in range(n):
                for b in range(n):
                    if a!=b and rng.random()<.23:
                        kind=EdgeType.SHARED_STATE if case%7==0 else EdgeType.FUNCTION_CALL
                        edge_specs.append((a,b,kind,ActivationCondition.ON_SIGNATURE_CHANGE))
            graph=abstract_graph(n,edge_specs); seeds={'unit_00'}
            mutating={'unit_00'} if case%2 else set()
            protected={f'unit_{n-1:02}'} if case%3==0 else set()
            for objective in CostObjective:
                expected,count,regions=independent_enum(graph,seeds,mutating,protected,objective)
                got,strats,ev=solve_minimum_cost_region(graph,seeds,mutating,'Modify unit_00.',objective,explicit_protected_sinks=protected)
                match=(not ev.is_feasible and math.isinf(expected)) or (ev.is_feasible and abs(ev.achieved_cost-expected)<1e-4)
                rows.append({'case':case,'nodes':n,'edges':len(edge_specs),'objective':objective.value,'oracle_feasible_assignments':count,
                    'oracle_cost':None if math.isinf(expected) else expected,'implementation_cost':None if math.isinf(ev.achieved_cost) else ev.achieved_cost,
                    'selected':sorted(got),'status':ev.certification_status,'matches_independent_numeric_oracle':match})
        return {'comparisons':len(rows),'matches':sum(r['matches_independent_numeric_oracle'] for r in rows),'rows':rows,
            'scope':'Finite numerical formulation only. Oracle does not call submitted compatibility/cost/enumeration helpers. No semantic program claim.'}
    run('independent_exhaustive',exhaustive_probe)
    def protected_and_unknown():
        graph=abstract_graph(2,[(0,1,EdgeType.FUNCTION_CALL,ActivationCondition.ON_SIGNATURE_CHANGE)])
        out,_,ev=solve_minimum_cost_region(graph,{'unit_00'},{'unit_00'},'Modify unit_00 with required second positional parameter.',explicit_protected_sinks={'unit_01'})
        with patch('scopelock.region_optimizer.milp',return_value=SimpleNamespace(success=False,x=None,status=1,message='Time limit reached')):
            timeout=solve_minimum_cost_region(graph,{'unit_00'},set(),'Modify unit_00.')[2]
        return {'protected_conflict':{'selected':sorted(out),'status':ev.certification_status,'feasible':ev.is_feasible},
            'simulated_solver_timeout':{'real_mock_status':1,'reported_status':timeout.certification_status,'protected_sinks':list(timeout.protected_sinks),'reason':timeout.infeasibility_reason},
            'lines':['region_optimizer.py:555-559','region_optimizer.py:628-653']}
    run('protected_vs_unknown',protected_and_unknown)
    def mandatory_redirection():
        src='WITH source_orders AS (SELECT amount FROM orders), target_ledger AS (SELECT amount FROM source_orders), protected_audit AS (SELECT COUNT(*) AS n FROM source_orders) SELECT amount FROM target_ledger;'
        graph=extract_pdg(src,'sql')
        seeds={'source_orders','target_ledger'}
        out,_,ev=solve_minimum_cost_region(graph,seeds,set(),'Modify source_orders and target_ledger. Keep protected_audit unchanged.')
        return {'requested_mandatory_seeds':sorted(seeds),'selected':sorted(out),'certificate_mandatory_seeds':list(ev.mandatory_seeds),
            'omitted_mandatory_seeds':sorted(seeds-out),'disjunctive_clauses':list(ev.disjunctive_seed_clauses),
            'lines':['region_optimizer.py:238-271','region_optimizer.py:718-740']}
    run('mandatory_seed_redirection',mandatory_redirection)
    def diagnose_probe():
        src='def producer(x):\n    return x\n\ndef caller_alpha(x):\n    return producer(x)\n\ndef caller_zeta(x):\n    return producer(x)\n'
        graph=extract_pdg(src,'python')
        report=ThreeLevelVerificationReport(True,'',VerificationOutcome.PROVED,2,(),('producer',),VerificationOutcome.VIOLATED,
            interface_violations=['caller_zeta: producer is missing a required positional argument'])
        ce=diagnose_counterexample(1,graph,{'producer'},{'producer':RepairStrategy.COMPATIBLE_ADAPTER},set(),report,False,'')
        return {'explicitly_named_failing_unit':'caller_zeta','diagnosed_failing_unit':ce.failing_unit,
            'scope_insufficiency_claimed':ce.is_scope_insufficiency,'recommended_unlocks':list(ce.recommended_unlock_units),
            'mode_refutation':ce.refuted_cut_mode_triple,'justification':ce.justification,
            'lines':['adaptive_closure.py:133-179','adaptive_closure.py:470-475']}
    run('candidate_specific_diagnosis',diagnose_probe)
    def large_status():
        graph=abstract_graph(13,[])
        out,_,ev=solve_minimum_cost_region(graph,{'unit_00'},set(),'Modify unit_00.')
        return {'units':13,'status':ev.certification_status,'backend':ev.solver_backend,'exhaustive_count':ev.exhaustive_feasible_count,
            'cost':ev.achieved_cost,'lower_bound':ev.strict_lower_bound_cost,
            'lines':['region_optimizer.py:668-697']}
    run('large_solver_certificate',large_status)
    def comparison_scope():
        rows=run_exhaustive_small_instance_optimization_comparison()
        return {'canonical_fixture_count':len(rows),'rows':rows,'all_graphs_enumerated':False,
            'mode_assignment_enumeration_is_internal':True,'lines':['semantic_cut.py:199-316','region_optimizer.py:673-697','region_optimizer.py:755-832']}
    run('submitted_comparison_scope',comparison_scope)
    def static_coupling_and_oracle():
        live=ast.parse((SOURCE/'scopelock/gpu_baselines_and_runner.py').read_text())
        fn=next(n for n in live.body if isinstance(n,ast.FunctionDef) and n.name=='execute_single_method_on_task')
        calls=[n for n in ast.walk(fn) if isinstance(n,ast.Call)]
        adaptive=[n for n in calls if isinstance(n.func,ast.Name) and n.func.id=='run_cegar_adaptive_edit']
        heldout=[n.lineno for n in calls if isinstance(n.func,ast.Attribute) and n.func.attr=='heldout_oracle_fn']
        arg=[ast.unparse(k.value) for n in adaptive for k in n.keywords if k.arg=='task_oracle']
        return {'live_path_calls_adaptive':len(adaptive),'adaptive_task_oracle_expressions':arg,
            'heldout_call_sites_in_live_function':heldout,'positive':'Pre-delivery and held-out callback are separated in the live orchestration.',
            'limit':'Static code-flow evidence; no GPU or model execution. Does not prove all externally supplied callbacks leak-free.'}
    run('live_coupling_and_oracle_separation',static_coupling_and_oracle)
    after=source_hashes()
    output={'audit_scope':'V2.1 dependency/optimizer/adaptive safe numerical and AST audit',
            'python':sys.version,'packages':{p:importlib.metadata.version(p) for p in ['numpy','scipy']},
            'source_hashes':before,'source_unchanged':before==after,'findings':findings}
    path=BASE/'results/optimizer_repair_controls.json';path.write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({'saved':str(path),'source_unchanged':before==after,'probe_names':list(findings),
        'exhaustive':{k:v for k,v in findings.get('independent_exhaustive',{}).items() if k!='rows'},
        'errors':{k:v for k,v in findings.items() if 'probe_error' in v}},indent=2))

if __name__=='__main__':main()
