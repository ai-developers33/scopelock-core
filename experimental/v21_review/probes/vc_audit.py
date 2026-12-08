"""Independent benign CPython observations versus the uploaded V2.1 VC engines.

Runs only the fixed, visibly listed arithmetic/function snippets below. No
network, files, reflection, subprocess creation, or harness escape in snippets.
Original uploaded source is read-only. Usage: python probes/vc_audit.py.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source(body, prefix='', consumer='def consumer():\n    return producer()\n', suffix=''):
    return prefix + body + suffix + consumer


CASES = [
    dict(id='lexical_local_read_before_assignment', role='soundness_counterexample',
         original=source('def producer(flag: int):\n    if flag == 0:\n        return 5\n    x = 7\n    return x\n', 'x = 5\n', 'def consumer():\n    return producer(0)\n'),
         edited=source('def producer(flag: int):\n    if flag == 0:\n        return x\n    x = 7\n    return x\n', 'x = 5\n', 'def consumer():\n    return producer(0)\n'), legacy_arity=1,
         cause='Function-local assignment establishes lexical binding throughout the function, including reads before assignment.',
         lines=[['trusted_vc.py',659,664],['trusted_vc.py',519,546]], remedy='Track all lexical locals before translation; uninitialized reads must be modeled as UnboundLocalError or return UNKNOWN.'),
    dict(id='lexical_builtin_shadow', role='soundness_counterexample',
         original=source('def producer(x: int):\n    return abs(x)\n', consumer='def consumer():\n    return producer(-3)\n'),
         edited=source('def producer(x: int):\n    return abs(x)\n    abs = 0\n', consumer='def consumer():\n    return producer(-3)\n'), legacy_arity=1,
         cause='A later local binding shadows the builtin for the entire function; the compiler resolves it as builtin abs.',
         lines=[['trusted_vc.py',764,808]], remedy='Precompute lexical local bindings, including unreachable assignments, before builtin/function lookup.'),
    dict(id='forward_default_name', role='soundness_counterexample',
         original=source('def producer(x=7):\n    return x\n', suffix='LATER = 7\n'),
         edited=source('def producer(x=LATER):\n    return x\n', suffix='LATER = 7\n'), legacy_arity=0,
         cause='Defaults are recompiled in the final module environment instead of the definition-time environment.',
         lines=[['trusted_vc.py',206,216],['trusted_vc.py',493,510]], remedy='Capture definition-time binding snapshots and evaluation order, or conservatively allow only literal defaults.'),
    dict(id='annotation_evaluation_typeerror', role='soundness_counterexample',
         original=source('def producer(x: int=0):\n    return x + 1\n'),
         edited=source('def producer(x: int[0]=0):\n    return x + 1\n'), legacy_arity=0,
         cause='The annotation AST whitelist accepts int[0], but Python 3.12/3.13 evaluates it and raises TypeError at definition.',
         lines=[['trusted_vc.py',98,132],['trusted_vc.py',206,216]], remedy='Restrict annotations to validated builtin int/bool names or model annotation evaluation for the declared Python version.'),
    dict(id='boolean_actual_argument_sort', role='soundness_counterexample',
         original=source('def producer(x: int):\n    return x + 0\n', consumer='def consumer():\n    return producer(True)\n'),
         edited=source('def producer(x: int):\n    return x\n', consumer='def consumer():\n    return producer(True)\n'), legacy_arity=1,
         cause='Observed call shape is retained but actual Boolean argument sort is discarded; every fresh input is Int. Return type changes int(1) to bool(True).',
         lines=[['trusted_vc.py',1076,1084],['trusted_vc.py',1138,1146]], remedy='Require independently established runtime input sorts or compile actual call arguments; annotations alone are not runtime enforcement.'),
    dict(id='positive_commutative_integer_add', role='equivalence_control',
         original=source('def producer(x: int):\n    return x + 1\n', consumer='def consumer():\n    return producer(-3)\n'),
         edited=source('def producer(x: int):\n    return 1 + x\n', consumer='def consumer():\n    return producer(-3)\n'), legacy_arity=1),
    dict(id='positive_division_preserves_exception', role='equivalence_control',
         original=source('def producer(x: int):\n    return 10 // x\n', consumer='def consumer():\n    return producer(0)\n'),
         edited=source('def producer(x: int):\n    return (10 // x) + 0\n', consumer='def consumer():\n    return producer(0)\n'), legacy_arity=1),
    dict(id='positive_if_expression', role='equivalence_control',
         original=source('def producer(x: int):\n    if x == 0:\n        return 1\n    return 2\n', consumer='def consumer():\n    return producer(0)\n'),
         edited=source('def producer(x: int):\n    return 1 if x == 0 else 2\n', consumer='def consumer():\n    return producer(0)\n'), legacy_arity=1),
    dict(id='positive_default_compatible', role='equivalence_control',
         original=source('def producer(x=7):\n    return x\n'),
         edited=source('def producer(x=7, extra=0):\n    return x + extra\n'), legacy_arity=0),
    dict(id='positive_boolean_constant', role='equivalence_control',
         original=source('def producer():\n    return True and False\n'),
         edited=source('def producer():\n    return False\n'), legacy_arity=0),
    dict(id='negative_value_change', role='rejection_control',
         original=source('def producer(x: int):\n    return x + 1\n', consumer='def consumer():\n    return producer(2)\n'),
         edited=source('def producer(x: int):\n    return x + 2\n', consumer='def consumer():\n    return producer(2)\n'), legacy_arity=1),
    dict(id='negative_required_argument', role='rejection_control',
         original=source('def producer(x: int):\n    return x\n', consumer='def consumer():\n    return producer(2)\n'),
         edited=source('def producer(x: int, y: int):\n    return x + y\n', consumer='def consumer():\n    return producer(2)\n'), legacy_arity=1),
    dict(id='negative_discarded_division_error', role='rejection_control',
         original=source('def producer(x: int):\n    return 1\n', consumer='def consumer():\n    return producer(0)\n'),
         edited=source('def producer(x: int):\n    10 // x\n    return 1\n', consumer='def consumer():\n    return producer(0)\n'), legacy_arity=1),
]


def observe(artifact):
    tree=ast.parse(artifact)
    prohibited=(ast.Import,ast.ImportFrom,ast.Attribute,ast.Global,ast.Nonlocal,ast.While,ast.For,ast.ClassDef,
                ast.With,ast.Try,ast.Raise,ast.Delete,ast.Lambda,ast.ListComp,ast.DictComp,ast.SetComp,ast.GeneratorExp)
    if any(isinstance(n,prohibited) for n in ast.walk(tree)):
        raise ValueError('Probe contains a prohibited effectful/unsupported audit construct')
    if any(isinstance(n,ast.Call) and (not isinstance(n.func,ast.Name) or n.func.id not in {'producer','consumer','abs','min','max','int','bool'}) for n in ast.walk(tree)):
        raise ValueError('Probe contains an unapproved call')
    namespace={'__builtins__':{'int':int,'bool':bool,'abs':abs,'min':min,'max':max}}
    try:
        exec(compile(tree,'<reviewer-authored-benign-probe>','exec',dont_inherit=True),namespace)
    except Exception as exc:
        return {'phase':'module_definition','kind':'exception','exception_type':type(exc).__name__,'message':str(exc)}
    try:
        value=namespace['consumer']()
        return {'phase':'consumer_call','kind':'return','value_type':type(value).__name__,'value':value}
    except Exception as exc:
        return {'phase':'consumer_call','kind':'exception','exception_type':type(exc).__name__,'message':str(exc)}


def observation_key(value):
    return (value['phase'],value['kind'],value.get('exception_type'),value.get('value_type'),value.get('value'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=ROOT/'source')
    parser.add_argument('--out',type=Path,default=ROOT/'results/vc_audit.json')
    args=parser.parse_args()
    sys.path.insert(0,str(args.source))
    import z3
    from scopelock.trusted_vc import compile_and_prove_trusted_python_cut_vc
    from scopelock.rvc_prover import compile_and_discharge_python_cut_rvc
    result={'audit':'independent_v21_trusted_vc_semantics','python':platform.python_version(),
            'z3_version':z3.get_version_string(),'source_root':str(args.source.resolve()),
            'source_sha256':{name:hashlib.sha256((args.source/'scopelock'/name).read_bytes()).hexdigest()
                             for name in ('trusted_vc.py','rvc_prover.py')},
            'claims':'Finite benign counterexamples refute soundness; positive controls do not establish completeness or universal soundness.',
            'observations_include_return_type':True,'cases':[]}
    for case in CASES:
        row=dict(case)
        row['original_observation']=observe(case['original'])
        row['edited_observation']=observe(case['edited'])
        row['observably_different']=observation_key(row['original_observation'])!=observation_key(row['edited_observation'])
        row['backends']={}
        for backend in ('force_symbolic','force_z3'):
            trusted=compile_and_prove_trusted_python_cut_vc(case['original'],case['edited'],'producer','consumer',backend)
            wrapped=compile_and_discharge_python_cut_rvc(case['original'],case['edited'],'producer','consumer',case['legacy_arity'],backend)
            row['backends'][backend]={'trusted':asdict(trusted),'rvc':asdict(wrapped),
                'false_proved':row['observably_different'] and trusted.status=='PROVED'}
        result['cases'].append(row)
    result['summary']={'cases':len(result['cases']),
        'soundness_counterexamples':sum(r['role']=='soundness_counterexample' for r in result['cases']),
        'equivalence_controls':sum(r['role']=='equivalence_control' for r in result['cases']),
        'rejection_controls':sum(r['role']=='rejection_control' for r in result['cases']),
        'false_proved_cases_by_backend':{backend:sum(r['backends'][backend]['false_proved'] for r in result['cases']) for backend in ('force_symbolic','force_z3')}}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({'output':str(args.out.resolve()),'summary':result['summary']},indent=2))
    for row in result['cases']:
        print(row['id'],row['observably_different'],{b:(v['trusted']['status'],v['rvc']['status']) for b,v in row['backends'].items()})


if __name__=='__main__':
    main()
