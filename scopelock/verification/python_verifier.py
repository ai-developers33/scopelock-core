"""Relational SMT checking for an explicitly restricted pure Python fragment.

No candidate Python is executed in the parent. General finite examples execute
in the separate resource-limited oracle and never receive a PROVED outcome.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json

from ..semantic_contracts import VerificationResult, counterexample


class UnsupportedFragment(ValueError):
    pass


def _annotation(node):
    return None if node is None else ast.dump(node, include_attributes=False)


def function_signature(node):
    args = node.args
    return {"positional_only": [a.arg for a in args.posonlyargs],
            "positional": [a.arg for a in args.args],
            "defaults": [ast.dump(v, include_attributes=False) for v in args.defaults],
            "keyword_only": [a.arg for a in args.kwonlyargs],
            "keyword_defaults": [_annotation(v) for v in args.kw_defaults],
            "vararg": args.vararg.arg if args.vararg else None,
            "kwarg": args.kwarg.arg if args.kwarg else None,
            "annotations": {a.arg: _annotation(a.annotation) for a in
                            args.posonlyargs + args.args + args.kwonlyargs +
                            ([args.vararg] if args.vararg else []) + ([args.kwarg] if args.kwarg else [])},
            "return_annotation": _annotation(node.returns),
            "async": isinstance(node, ast.AsyncFunctionDef)}


def interface_inventory(source):
    tree = ast.parse(source)
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in result:
                raise ValueError("Duplicate declarations")
            result[node.name] = function_signature(node)
        elif isinstance(node, ast.ClassDef):
            result[node.name] = {"bases": [_annotation(x) for x in node.bases],
                                 "methods": {n.name: function_signature(n) for n in node.body
                                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}}
    return result


def check_static_calls(source):
    """Check direct in-module call binding; unresolved calls are reported unknown."""
    tree = ast.parse(source)
    functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    errors, unresolved = [], []
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
        scope = parents.get(call)
        while scope is not None and not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            scope = parents.get(scope)
        if scope is not None and isinstance(call.func, ast.Name):
            bound = {n.id for n in ast.walk(scope) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            bound.update(a.arg for a in scope.args.posonlyargs + scope.args.args + scope.args.kwonlyargs)
            if scope.args.vararg: bound.add(scope.args.vararg.arg)
            if scope.args.kwarg: bound.add(scope.args.kwarg.arg)
            if call.func.id in bound:
                unresolved.append({"line": call.lineno, "call": call.func.id, "reason": "locally bound callable or shadowed declaration"})
                continue
        if not isinstance(call.func, ast.Name) or call.func.id not in functions:
            unresolved.append({"line": call.lineno, "call": ast.unparse(call.func)})
            continue
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            unresolved.append({"line": call.lineno, "call": call.func.id, "reason": "dynamic argument expansion"})
            continue
        a = functions[call.func.id].args
        pos = a.posonlyargs + a.args
        first_default = len(pos) - len(a.defaults)
        parameters = []
        for i, arg in enumerate(pos):
            kind = inspect.Parameter.POSITIONAL_ONLY if i < len(a.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
            parameters.append(inspect.Parameter(arg.arg, kind, default=0 if i >= first_default else inspect.Parameter.empty))
        if a.vararg:
            parameters.append(inspect.Parameter(a.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
        for arg, default in zip(a.kwonlyargs, a.kw_defaults):
            parameters.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY,
                                                default=0 if default is not None else inspect.Parameter.empty))
        if a.kwarg:
            parameters.append(inspect.Parameter(a.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
        try:
            inspect.Signature(parameters).bind(*([0] * len(call.args)), **{k.arg: 0 for k in call.keywords})
        except TypeError as exc:
            errors.append({"line": call.lineno, "callee": call.func.id, "error": str(exc)})
    return errors, unresolved


class PureTranslator:
    """Integer/Boolean AST semantics, no Python eval/exec, no effects or recursion."""
    def __init__(self, source, max_nodes=5000):
        import z3
        self.z3 = z3
        tree = ast.parse(source)
        # ast.parse alone accepts constructs rejected by the compiler (for
        # example an unbound nonlocal declaration). Compilation performs static
        # validation only; candidate bytecode is never executed here.
        compile(tree, '<symbolic-artifact>', 'exec')
        if sum(1 for _ in ast.walk(tree)) > max_nodes:
            raise UnsupportedFragment("Program exceeds symbolic translation limit")
        self.functions = {}
        self.local_bindings = {}
        self.remaining_translation_steps = 20000
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if not isinstance(node, ast.FunctionDef):
                raise UnsupportedFragment("Only pure function declarations are supported; imports, classes, and module state are UNKNOWN")
            if node.name in self.functions:
                raise UnsupportedFragment("Duplicate function declarations")
            if node.decorator_list or node.args.kw_defaults or node.args.vararg or node.args.kwarg or node.args.kwonlyargs:
                raise UnsupportedFragment("Decorators, keyword-only and variadic signatures are unsupported")
            if any(not isinstance(v, ast.Constant) or type(v.value) not in {int, bool} for v in node.args.defaults):
                raise UnsupportedFragment("Only literal int/bool defaults are supported")
            for a in node.args.posonlyargs + node.args.args:
                if a.annotation is not None and not (isinstance(a.annotation, ast.Name) and a.annotation.id in {"int", "bool"}):
                    raise UnsupportedFragment("Only int/bool parameter annotations are supported")
            if node.returns is not None and not (isinstance(node.returns, ast.Name) and node.returns.id in {"int", "bool"}):
                raise UnsupportedFragment("Only int/bool return annotations are supported")
            # Validate the entire function, including unreachable statements.
            # Python determines generator status and local scope from all its
            # syntax; skipping text after a return is not a sound scope model.
            supported = (ast.Return, ast.Assign, ast.If, ast.Expr, ast.Constant, ast.Name,
                         ast.Load, ast.Store, ast.BinOp, ast.Add, ast.Sub, ast.Mult,
                         ast.UnaryOp, ast.UAdd, ast.USub, ast.Not, ast.Compare,
                         ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
                         ast.BoolOp, ast.And, ast.Or, ast.IfExp, ast.Call)
            bindings = {a.arg for a in node.args.posonlyargs + node.args.args}
            for statement in node.body:
                for part in ast.walk(statement):
                    if not isinstance(part, supported):
                        raise UnsupportedFragment("Unsupported whole-function syntax: " + type(part).__name__)
                    if isinstance(part, ast.Assign) and (len(part.targets) != 1 or not isinstance(part.targets[0], ast.Name)):
                        raise UnsupportedFragment("Only single-name local assignments are supported")
                    if isinstance(part, ast.Expr) and not (isinstance(part.value, ast.Constant) and isinstance(part.value.value, str)):
                        raise UnsupportedFragment("Only docstring expression statements are supported")
                    if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Store):
                        bindings.add(part.id)
            self.local_bindings[node.name] = bindings
            self.functions[node.name] = node

    def call(self, name, arguments, stack=()):
        if name not in self.functions:
            raise UnsupportedFragment("External or unresolved call: " + name)
        if name in stack or len(stack) >= 24:
            raise UnsupportedFragment("Recursive or overly deep calls are unsupported")
        node = self.functions[name]
        params = node.args.posonlyargs + node.args.args
        if not len(params) - len(node.args.defaults) <= len(arguments) <= len(params):
            raise UnsupportedFragment("Incompatible function arity")
        missing = len(params) - len(arguments)
        if missing:
            arguments = list(arguments) + [self.expr(v, {}, stack) for v in node.args.defaults[-missing:]]
        for p, arg in zip(params, arguments):
            if p.annotation is not None:
                wanted = self.z3.is_bool(arg) if p.annotation.id == "bool" else self.z3.is_int(arg)
                if not wanted:
                    raise UnsupportedFragment("Argument sort conflicts with annotation")
        result = self.block(node.body, dict(zip([a.arg for a in params], arguments)), stack + (name,))
        if node.returns is not None:
            wanted = self.z3.is_bool(result) if node.returns.id == "bool" else self.z3.is_int(result)
            if not wanted:
                raise UnsupportedFragment("Return sort conflicts with annotation")
        return result

    def block(self, statements, env, stack):
        self.remaining_translation_steps -= 1
        if self.remaining_translation_steps < 0:
            raise UnsupportedFragment("Finite symbolic translation budget exhausted")
        if not statements:
            raise UnsupportedFragment("Every supported path must return an int or bool")
        stmt, rest = statements[0], statements[1:]
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            return self.expr(stmt.value, env, stack)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return self.block(rest, env, stack)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            env = {**env, stmt.targets[0].id: self.expr(stmt.value, env, stack)}
            return self.block(rest, env, stack)
        if isinstance(stmt, ast.If):
            condition = self.expr(stmt.test, env, stack)
            if not self.z3.is_bool(condition):
                raise UnsupportedFragment("Boolean conditions required; implicit truthiness unsupported")
            yes = self.block(stmt.body + rest, dict(env), stack)
            no = self.block(stmt.orelse + rest, dict(env), stack)
            if yes.sort() != no.sort():
                raise UnsupportedFragment("Branch return types differ")
            return self.z3.If(condition, yes, no)
        raise UnsupportedFragment("Unsupported statement: " + type(stmt).__name__)

    def expr(self, node, env, stack=()):
        self.remaining_translation_steps -= 1
        if self.remaining_translation_steps < 0:
            raise UnsupportedFragment("Finite symbolic translation budget exhausted")
        z = self.z3
        if isinstance(node, ast.Constant):
            if type(node.value) is bool:
                return z.BoolVal(node.value)
            if type(node.value) is int:
                return z.IntVal(node.value)
            raise UnsupportedFragment("Only integer and Boolean literals are supported")
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise UnsupportedFragment("Global state or unbound symbol: " + node.id)
            return env[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = self.expr(node.left, env, stack), self.expr(node.right, env, stack)
            if not z.is_int(left) or not z.is_int(right):
                raise UnsupportedFragment("Arithmetic requires integers, excluding bool-as-int coercion")
            return left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand, env, stack)
            if isinstance(node.op, ast.Not) and z.is_bool(value): return z.Not(value)
            if isinstance(node.op, ast.USub) and z.is_int(value): return -value
            if isinstance(node.op, ast.UAdd) and z.is_int(value): return value
            raise UnsupportedFragment("Unsupported unary operation or sort")
        if isinstance(node, ast.Compare):
            values = [self.expr(n, env, stack) for n in [node.left] + node.comparators]
            terms = []
            for a, op, b in zip(values, node.ops, values[1:]):
                if a.sort() != b.sort(): raise UnsupportedFragment("Mixed comparison sorts")
                if isinstance(op, ast.Eq): terms.append(a == b)
                elif isinstance(op, ast.NotEq): terms.append(a != b)
                elif not z.is_int(a): raise UnsupportedFragment("Ordering requires integers")
                elif isinstance(op, ast.Lt): terms.append(a < b)
                elif isinstance(op, ast.LtE): terms.append(a <= b)
                elif isinstance(op, ast.Gt): terms.append(a > b)
                elif isinstance(op, ast.GtE): terms.append(a >= b)
                else: raise UnsupportedFragment("Unsupported comparison")
            return z.And(*terms)
        if isinstance(node, ast.BoolOp):
            terms = [self.expr(v, env, stack) for v in node.values]
            if not all(z.is_bool(t) for t in terms):
                raise UnsupportedFragment("and/or require Boolean values in this fragment")
            return z.And(*terms) if isinstance(node.op, ast.And) else z.Or(*terms)
        if isinstance(node, ast.IfExp):
            c, a, b = [self.expr(v, env, stack) for v in (node.test, node.body, node.orelse)]
            if not z.is_bool(c) or a.sort() != b.sort(): raise UnsupportedFragment("Unsupported conditional sorts")
            return z.If(c, a, b)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id in env or (stack and node.func.id in self.local_bindings[stack[-1]]):
                raise UnsupportedFragment("Calls through a locally bound value are unsupported")
            return self.call(node.func.id, [self.expr(a, env, stack) for a in node.args], stack)
        raise UnsupportedFragment("Unsupported expression: " + type(node).__name__)


def verify_smt(original, edited, contract, timeout=15):
    try:
        import z3
    except ImportError:
        return VerificationResult("UNKNOWN", "bounded_integer_smt", evidence={"error": "z3-solver unavailable"})
    assumptions = ["Exact mathematical integers and Booleans; no floats or machine overflow.",
                   "Only the documented pure, acyclic AST fragment is modeled; no mutable state, aliasing, reflection, external calls or nondeterminism.",
                   "The AST-to-SMT translation and the installed Z3 solver are trusted; verification reruns the solver, not a proof-trace checker.",
                   "Only the named function's return value on the declared input domain is observed; timing and resource use are excluded."]
    try:
        before, after = PureTranslator(original), PureTranslator(edited)
        unit = contract["unit"]
        if unit not in after.functions:
            return VerificationResult("VIOLATED", "bounded_integer_smt", assumptions,
                                      counterexamples=[counterexample(contract, "invalid_cross_unit_reference", {"missing_function": unit})])
        node = after.functions[unit]
        names = [a.arg for a in node.args.posonlyargs + node.args.args]
        specs = contract["inputs"]
        if set(specs) != set(names): raise UnsupportedFragment("Input domains must cover exactly the function parameters")
        env, constraints = {}, []
        for name in names:
            spec = specs[name]
            if spec["type"] == "bool": env[name] = z3.Bool(name)
            elif spec["type"] == "int":
                if type(spec.get("min")) is not int or type(spec.get("max")) is not int or spec["min"] > spec["max"]:
                    raise UnsupportedFragment("Integer domains require valid finite min/max bounds")
                env[name] = z3.Int(name)
                constraints += [env[name] >= spec["min"], env[name] <= spec["max"]]
            else: raise UnsupportedFragment("Only int/bool domains are supported")
        new = after.call(unit, [env[n] for n in names])
        if contract["kind"] == "python_smt_equivalence":
            if unit not in before.functions: raise UnsupportedFragment("Original function is absent")
            old_names = [a.arg for a in before.functions[unit].args.posonlyargs + before.functions[unit].args.args]
            if old_names != names: raise UnsupportedFragment("Relational function parameter names/order changed")
            old = before.call(unit, [env[n] for n in names])
            if old.sort() != new.sort():
                return VerificationResult("VIOLATED", "bounded_integer_smt", assumptions,
                                          counterexamples=[counterexample(contract, "type_mismatch", {"original": str(old.sort()), "edited": str(new.sort())})])
            violation = old != new
        else:
            property_node = ast.parse(contract["postcondition"], mode="eval").body
            prop = after.expr(property_node, {**env, "result": new})
            if not z3.is_bool(prop): raise UnsupportedFragment("Postcondition must be Boolean")
            violation = z3.Not(prop)
        solver = z3.Solver(); solver.set(timeout=max(1, int(timeout * 1000)))
        solver.add(*constraints, violation)
        query = solver.to_smt2()
        answer = solver.check()
        evidence = {"solver": "z3", "solver_version": z3.get_version_string(),
                    "query_sha256": hashlib.sha256(query.encode()).hexdigest(), "smt2": query,
                    "result": str(answer), "domain": specs}
        if answer == z3.unsat:
            return VerificationResult("PROVED", "bounded_integer_smt", assumptions, evidence)
        if answer == z3.sat:
            model = solver.model()
            witness = {n: str(model.eval(v, model_completion=True)) for n, v in env.items()}
            evidence["counterexample_inputs"] = witness
            return VerificationResult("VIOLATED", "bounded_integer_smt", assumptions, evidence,
                                      [counterexample(contract, "unexpected_observable_change" if contract["kind"] == "python_smt_equivalence" else "failed_engineering_invariant", witness)])
        evidence["reason_unknown"] = solver.reason_unknown()
        return VerificationResult("UNKNOWN", "bounded_integer_smt", assumptions, evidence)
    except (UnsupportedFragment, SyntaxError, KeyError, TypeError, z3.Z3Exception) as exc:
        return VerificationResult("UNKNOWN", "bounded_integer_smt", assumptions, {"error": str(exc)})


def _run_cases(source, unit, cases, oracle_python, timeout):
    from ..experiments.sandbox import evaluate_isolated
    script = ("import json\n"
              f"_namespace = {{}}\nexec(compile({source!r}, '<artifact>', 'exec'), _namespace)\n"
              f"_cases = json.loads({json.dumps(cases)!r})\n_results = []\n"
              "for _case in _cases:\n"
              "    try:\n"
              f"        _value = _namespace[{unit!r}](*_case.get('args', []), **_case.get('kwargs', {{}}))\n"
              "    except BaseException as _error:\n"
              "        _results.append({'error_type': type(_error).__name__, 'error': str(_error)})\n"
              "    else:\n"
              "        try:\n"
              "            json.dumps(_value, allow_nan=False)\n"
              "            _results.append({'value': _value})\n"
              "        except BaseException as _error:\n"
              "            _results.append({'unsupported_observation':type(_error).__name__})\n"
              "print('SCOPELOCK_OBSERVATIONS=' + json.dumps(_results, allow_nan=False, sort_keys=True))\n")
    result = evaluate_isolated({"candidate": script, "fixture": {"kind": "probe"}},
                               timeout=timeout, python_executable=oracle_python)
    if not result.get("joint_success"):
        return None, result
    lines = [line for line in result.get("test_log", "").splitlines() if line.startswith("SCOPELOCK_OBSERVATIONS=")]
    if len(lines) != 1:
        return None, {**result, "error": "Missing or ambiguous observation output"}
    try:
        values = json.loads(lines[0].split("=", 1)[1])
        if not isinstance(values, list) or len(values) != len(cases): raise ValueError("Observation count mismatch")
        if any("unsupported_observation" in value for value in values):
            return None, {**result, "error": "Return value is outside the finite JSON observation model"}
        return values, result
    except ValueError as exc:
        return None, {**result, "error": str(exc)}


def verify_python_contract(original, edited, contract, oracle_python=None, timeout=15):
    kind = contract["kind"]
    if kind in {"python_smt_equivalence", "python_smt_property"}:
        return verify_smt(original, edited, contract, timeout)
    if kind in {"python_interface", "interface_preservation"}:
        before, after = interface_inventory(original), interface_inventory(edited)
        units = contract.get("units", [contract.get("unit")])
        expected = contract.get("expected", {u: before[u] for u in units if u in before})
        actual = {u: after.get(u) for u in units}
        valid = bool(units) and all(u is not None for u in units) and expected == actual
        return VerificationResult("PROVED" if valid else "VIOLATED", "static_signature_equality",
                                  ["Syntactic signatures and annotations only; no guarantee about arbitrary runtime values."],
                                  {"expected": expected, "actual": actual},
                                  [] if valid else [counterexample(contract, "signature_incompatibility", {"expected": expected, "actual": actual}, units)])
    if kind not in {"python_differential", "python_examples"}:
        raise ValueError("Unsupported Python contract kind")
    cases = contract["cases"]
    if not isinstance(cases, list) or not cases or len(cases) > 100:
        raise ValueError("Finite contracts require 1 to 100 cases")
    values, new_run = _run_cases(edited, contract["unit"], cases, oracle_python, timeout)
    assumptions = ["Finite executable examples; passing is evidence, not universal proof.",
                   "Fresh isolated processes per artifact; declared case order retained; only JSON return values and exceptions observed.",
                   "The test instrumentation assumes non-adversarial code and does not certify absence of all side effects."]
    evidence = {"case_count": len(cases), "edited_observations": values, "edited_run": new_run}
    if values is None:
        return VerificationResult("UNKNOWN", "isolated_finite_execution", assumptions, evidence)
    if kind == "python_differential":
        expected, old_run = _run_cases(original, contract["unit"], cases, oracle_python, timeout)
        evidence.update(original_observations=expected, original_run=old_run)
        if expected is None:
            return VerificationResult("UNKNOWN", "isolated_finite_execution", assumptions, evidence)
    else:
        expected = [{"error_type": c["expected_error"]["type"], "error": c["expected_error"]["message"]}
                    if "expected_error" in c else {"value": c["expected"]} for c in cases]
        evidence["expected_observations"] = expected
    def canonical(value):
        return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    mismatches = [{"case": c, "expected": a, "actual": b} for c, a, b in zip(cases, expected, values) if canonical(a) != canonical(b)]
    return VerificationResult("VIOLATED" if mismatches else "TESTED", "isolated_finite_execution", assumptions, evidence,
                              [counterexample(contract, "unexpected_observable_change" if kind == "python_differential" else "failed_engineering_invariant", m) for m in mismatches])
