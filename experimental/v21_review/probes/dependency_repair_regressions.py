"""Safe AST and finite-numerical repaired-dependency regression controls.
No candidate/model source is executed. Python compile validates scopes only.
"""
from __future__ import annotations
import hashlib, json, sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE/'revised'))
from optimizer_repair_controls import abstract_graph
from scopelock.pdg import extract_pdg, EdgeType, ActivationCondition, _finalize_graph_sccs_and_transitivity
from scopelock.closure import compute_signature_adaptive_closure
from scopelock.region_optimizer import solve_minimum_cost_region, CostObjective
from scopelock.semantic_cut import solve_relational_semantic_cut

rows=[]
def control(name, fn):
    try:
        detail=fn(); rows.append({'name':name,'passed':True,'detail':detail})
    except Exception as exc: rows.append({'name':name,'passed':False,'error':type(exc).__name__+': '+str(exc)})
def check(condition, detail):
    assert condition, str(detail)
    return detail

def rejected_source(source):
    try: extract_pdg(source,'python')
    except (SyntaxError,ValueError) as exc: return {'outcome':type(exc).__name__,'message':str(exc)}
    raise AssertionError('Unsupported/invalid source accepted')
control('invalid_nonlocal_scope',lambda:rejected_source('def target(x):\n    return x\n    nonlocal y\n'))
control('invalid_global_order',lambda:rejected_source('def target(x):\n    return helper(x)\n    global helper\n'))
control('overlapping_same_line_units',lambda:rejected_source('left=1; right=2\n'))
control('duplicate_top_level_unit',lambda:rejected_source('def target(x):\n return x\ndef target(x):\n return x+1\n'))

def unresolved_source(source,unit='target',require_write=None,require_alias=False):
    graph=extract_pdg(source,'python'); effect=graph.units[unit].effects
    attribution=compute_signature_adaptive_closure('Optimize '+unit+'.',graph)
    assert effect.unresolved_references or effect.has_dynamic_reflection or effect.has_external_io_or_nondet or effect.mutates_input_aliases
    assert attribution.abstained
    if require_write: assert require_write in effect.writes_globals
    if require_alias: assert effect.mutates_input_aliases
    return {'unknown_reasons':list(effect.unresolved_references),'abstained':attribution.abstained,
            'writes':list(effect.writes_globals),'alias_mutation':effect.mutates_input_aliases}
control('global_sort_is_not_pure',lambda:unresolved_source('values=[2,1]\ndef target(x):\n    values.sort()\n    return x\ndef observer():\n    return values[0]\n',require_write='values'))
control('input_sort_is_not_pure',lambda:unresolved_source('def target(values):\n    values.sort()\n    return values\n',require_alias=True))
control('aliased_subscript_mutation_unknown',lambda:unresolved_source('def target(values):\n    alias=values\n    alias[0]=1\n    return 0\n',require_alias=True))
control('descriptor_access_unknown',lambda:unresolved_source('def target(value):\n    return value.attribute\n'))
control('shadowed_builtin_call_unknown',lambda:unresolved_source('def target(len,values):\n    return len(values)\n'))
control('module_import_unknown',lambda:unresolved_source('import math\ndef target(x):\n    return x\n'))
control('wildcard_import_unknown',lambda:unresolved_source('from imaginary import *\ndef target(x):\n    return x\n'))
control('module_side_effect_unknown',lambda:unresolved_source('print(1)\ndef target(x):\n    return x\n'))
control('mutable_default_unknown',lambda:unresolved_source('def target(values=[]):\n    return values\n'))
control('parameter_inplace_operator_unknown',lambda:unresolved_source('def target(values):\n    values += [1]\n    return values\n',require_alias=True))

def default_digest():
    a=extract_pdg('def target(x=1):\n return x\n','python')
    b=extract_pdg('def target(x=2):\n return x\n','python')
    c=extract_pdg('def target(x=1):\n return x+1\n','python')
    return check(a.units['target'].signature_repr!=b.units['target'].signature_repr and a.graph_digest()!=c.graph_digest(),{'default_change_changes_signature':True,'body_change_changes_graph_digest':True})
control('default_values_and_body_digest_bound',default_digest)

def mixed_chain():
    g=abstract_graph(5,[(0,1,EdgeType.INTERFACE_SIGNATURE,ActivationCondition.ON_SIGNATURE_CHANGE),
        (1,2,EdgeType.DATA_FLOW,ActivationCondition.ALWAYS),(2,3,EdgeType.DATA_FLOW,ActivationCondition.ALWAYS),
        (3,1,EdgeType.DATA_FLOW,ActivationCondition.ALWAYS)])
    g=_finalize_graph_sccs_and_transitivity(g)
    c=compute_signature_adaptive_closure('Add a parameter to unit_00.',g)
    expected=set(g.unit_order[:4]);assert c.closed_region==expected and not c.abstained
    out,_,ev=solve_minimum_cost_region(g,{'unit_00'},{'unit_00'},'Add a parameter to unit_00.',allow_level_b_alternatives=False)
    assert out==expected and ev.is_feasible
    assert c.inclusion_reasons['unit_03'].witness_path==tuple(ev.witness_paths['unit_03'])
    return {'closure_region':sorted(c.closed_region),'level_a_region':sorted(out),'iterations':c.fixed_point_iterations,'path':ev.witness_paths['unit_03']}
control('fixed_point_mixed_activation_cycle_disconnected',mixed_chain)

def conditional_no_false_prediction():
    g=abstract_graph(3,[(0,1,EdgeType.INTERFACE_SIGNATURE,ActivationCondition.ON_SIGNATURE_CHANGE),(1,2,EdgeType.INTERFACE_SIGNATURE,ActivationCondition.ON_SIGNATURE_CHANGE)])
    c=compute_signature_adaptive_closure('Add a parameter to unit_00.',g,draft_probes={'unit_01':g.units['unit_01'].signature_repr})
    return check(c.closed_region=={'unit_00','unit_01'},{'region':sorted(c.closed_region),'explicit_unchanged_caller_interface_does_not_activate_next_edge':True})
control('unchanged_intermediate_interface_stops_conditional_edge',conditional_no_false_prediction)

def optional_cycle():
    g=abstract_graph(2,[(0,1,EdgeType.INTERFACE_SIGNATURE,ActivationCondition.ON_SIGNATURE_CHANGE),(1,0,EdgeType.INTERFACE_SIGNATURE,ActivationCondition.ON_SIGNATURE_CHANGE)])
    g.edges=[replace(e,is_mandatory_on_activation=False) for e in g.edges]
    g=_finalize_graph_sccs_and_transitivity(g)
    c=compute_signature_adaptive_closure('Add a parameter to unit_00.',g)
    return check(c.closed_region=={'unit_00'},{'region':sorted(c.closed_region),'cycle_annotations_do_not_promote_optional_edges':True})
control('optional_cycle_does_not_create_obligations',optional_cycle)

def all_seeds():
    g=abstract_graph(3,[])
    c=compute_signature_adaptive_closure('Modify unit_00 and also unit_02. Keep unit_01 unchanged.',g)
    return check(c.seed_units=={'unit_00','unit_02'},{'seeds':sorted(c.seed_units)})
control('multiple_targets_exclude_protected_mentions',all_seeds)

def threshold_bound():
    try:compute_signature_adaptive_closure('Modify unit_00.',abstract_graph(1,[]),seed_ratio_threshold=0)
    except ValueError:return {'invalid_threshold_rejected':True}
    raise AssertionError('Invalid ratio accepted')
control('invalid_ratio_rejected',threshold_bound)

def unknown_activation():
    g=abstract_graph(2,[(0,1,EdgeType.DATA_FLOW,ActivationCondition.CONSERVATIVE_UNKNOWN)])
    c=compute_signature_adaptive_closure('Modify unit_00.',g)
    return check(c.closed_region==set(g.unit_order) and c.abstained,{'region':sorted(c.closed_region),'abstained':c.abstained})
control('unknown_activation_abstains_after_conservative_propagation',unknown_activation)

def literal_positive():
    g=extract_pdg('def target(x):\n    return abs(x) + 1\n','python')
    c=compute_signature_adaptive_closure('Optimize target.',g)
    return check(g.units['target'].effects.is_pure_and_resolved and not c.abstained,{'known_builtin_not_misclassified_unknown':True})
control('known_builtin_positive_control',literal_positive)

def malformed_solver():
    g=abstract_graph(2,[])
    with patch('scopelock.region_optimizer.milp',return_value=SimpleNamespace(success=True,x=np.zeros(8),status=0,message='invalid mock assignment',mip_dual_bound=0)):
        out,_,ev=solve_minimum_cost_region(g,{'unit_00'},set(),'Modify unit_00.')
    return check(not ev.is_feasible and ev.certification_status=='UNKNOWN_SOLVER',{'status':ev.certification_status,'reason':ev.infeasibility_reason})
control('invalid_solver_assignment_rejected',malformed_solver)

def wrapper_timeout():
    with patch('scopelock.region_optimizer.milp',return_value=SimpleNamespace(success=False,x=None,status=1,message='Time limit reached')):
        ev=solve_relational_semantic_cut(abstract_graph(2,[]),{'unit_00'},'Modify unit_00.')
    return check(ev.status=='UNKNOWN_SOLVER' and not ev.is_feasible,{'wrapper_status':ev.status,'feasible':ev.is_feasible})
control('semantic_cut_preserves_unknown_solver_status',wrapper_timeout)

frozen_before=json.loads((BASE/'results/optimizer_audit.json').read_text())['source_hashes']
frozen_after={str(p.relative_to(BASE/'source')):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((BASE/'source').rglob('*.py'))}
result={'scope':'AST/finite numerical controls only; no generated code execution or GPU results','controls':rows,'passed':sum(r['passed'] for r in rows),'total':len(rows),'frozen_source_unchanged':frozen_before==frozen_after}
path=BASE/'results/dependency_repair_regressions.json';path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'saved':str(path),'passed':result['passed'],'total':len(rows),'frozen_source_unchanged':result['frozen_source_unchanged'],'failures':[r for r in rows if not r['passed']]},indent=2))
