"""Conservative syntactic Python effects; dynamic effects remain explicit."""
from __future__ import annotations
import ast
import builtins
from dataclasses import dataclass, field

@dataclass
class UnitEffects:
    reads: set[str] = field(default_factory=set)
    calls: set[str] = field(default_factory=set)
    control_reads: set[str] = field(default_factory=set)
    type_reads: set[str] = field(default_factory=set)
    shared_reads: set[str] = field(default_factory=set)
    shared_writes: set[str] = field(default_factory=set)
    unknown: list[dict] = field(default_factory=list)

def analyze_python_unit(node, known_symbols, imports):
    result = UnitEffects()
    globals_ = {name for n in ast.walk(node) if isinstance(n, (ast.Global, ast.Nonlocal)) for name in n.names}
    bound = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Param))}
    bound |= {n.arg for n in ast.walk(node) if isinstance(n, ast.arg)}
    bound -= globals_
    if isinstance(node, (ast.Assign, ast.AnnAssign)): bound = set()
    builtin_names = set(dir(builtins))
    def unknown(symbol, reason):
        item = {'symbol': symbol, 'reason': reason}
        if item not in result.unknown: result.unknown.append(item)
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
            if n.id in known_symbols:
                result.reads.add(n.id); result.shared_reads.add(n.id)
            elif n.id in imports:
                unknown(n.id, 'Imported global value has no declared effect or state contract')
            elif n.id not in builtin_names:
                unknown(n.id, 'Unbound global name or unresolved external dependency')
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id in globals_:
            result.shared_writes.add(n.id)
            if n.id not in known_symbols:
                unknown(n.id, 'Write/delete to an undeclared module variable changes an unmodeled namespace')
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                name = n.func.id
                if name in known_symbols and name not in bound: result.calls.add(name)
                elif name in bound:
                    unknown(name, 'A local/parameter callable shadows any global or builtin binding')
                elif name in {'eval','exec','getattr','setattr','delattr','globals','locals','__import__','open','input','print','id','hash','breakpoint','help','vars','dir'}:
                    unknown(name, 'Reflection, dynamic namespace access or external I/O is not modeled')
                elif name not in builtin_names: unknown(name, 'Indirect, imported or unresolved callable needs an effect contract')
            else: unknown(ast.unparse(n.func), 'Attribute/higher-order call: dispatch and alias effects are unresolved')
        if isinstance(n, (ast.If, ast.While, ast.IfExp, ast.Assert)):
            result.control_reads |= {x.id for x in ast.walk(n.test) if isinstance(x, ast.Name) and x.id not in bound}
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations = [a.annotation for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs if a.annotation]
            if n.returns: annotations.append(n.returns)
            for annotation in annotations: result.type_reads |= {x.id for x in ast.walk(annotation) if isinstance(x, ast.Name)}
        if isinstance(n, ast.ClassDef):
            for base in n.bases: result.type_reads |= {x.id for x in ast.walk(base) if isinstance(x, ast.Name)}
            unknown(n.name, 'Classes may carry descriptors, mutable attributes and dynamic dispatch')
        if isinstance(n, (ast.Attribute, ast.Subscript)) and isinstance(n.ctx, (ast.Store, ast.Del)):
            unknown(ast.unparse(n), 'Attribute/subscript mutation may alias protected state')
        if isinstance(n, (ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            unknown(type(n).__name__, 'Async/generator interleaving is outside the sequential effect fragment')
        if isinstance(n, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            unknown(type(n).__name__, 'Nested expression scopes require separate lexical capture analysis')
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not node:
            unknown(n.name, 'Nested functions require lexical capture and alias analysis')
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.decorator_list:
            unknown(getattr(n, 'name', 'decorator'), 'Decorators may replace interfaces or introduce effects')
    return result
