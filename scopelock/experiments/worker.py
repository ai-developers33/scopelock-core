"""Child-only oracle entry point. Run through sandbox.evaluate_isolated."""
from __future__ import annotations

import ast
import contextlib
import json
import math
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def same_rows(a, b):
    if len(a) != len(b):
        return False
    for r1, r2 in zip(a, b):
        if len(r1) != len(r2):
            return False
        for x, y in zip(r1, r2):
            if x is None or y is None:
                if x is not y:
                    return False
            elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
                if not math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-6):
                    return False
            elif x != y:
                return False
    return True


def strict_legacy_sql(task, candidate):
    from scopelock.benchmarks import _build_sqlite_conn
    from scopelock.pdg import extract_pdg
    from scopelock.automaton import compile_splice_plan, assemble_spliced_artifact
    p0 = extract_pdg(task.original_source, "sql")
    plan = compile_splice_plan(p0, task.gold_closed_units)
    gold, _ = assemble_spliced_artifact(plan, {
        i: task.gold_unit_edits[h.unit_ids[0]] for i, h in enumerate(plan.holes)})
    pc = extract_pdg(candidate, "sql")
    valid, target, preservation = True, True, True
    fixtures = [None, [], [
        (1, "A", 150.0, 10.0, "SETTLED", 3),
        (1, "A", 150.0, 10.0, "SETTLED", 3),
        (2, "B", 50.0, None, "SETTLED", 4),
        (3, "B", 500.0, 650.0, "SETTLED", None),
        (4, "C", None, 0.0, "SETTLED", 1),
        (5, "D", 900.0, 1.0, "PENDING", 5),
        (6, None, 100.0, 2.0, "SETTLED", 2),
    ]]
    for rows in fixtures:
        con = _build_sqlite_conn()
        try:
            if rows is not None:
                con.execute("DELETE FROM orders")
                con.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", rows)
            try:
                target &= same_rows(con.execute(candidate).fetchall(), con.execute(gold).fetchall())
            except Exception:
                valid = target = False
            try:
                def preserved_query(pdg):
                    return ("WITH " + pdg.units["settled_orders"].source_text + ", "
                            + pdg.units["vip_accounts"].source_text
                            + " SELECT s.order_id, COALESCE(v.vip_cnt,0) FROM settled_orders s"
                            + " LEFT JOIN vip_accounts v ON s.region=v.region ORDER BY s.order_id")
                preservation &= same_rows(con.execute(preserved_query(pc)).fetchall(),
                                          con.execute(preserved_query(p0)).fetchall())
            except Exception:
                preservation = False
        finally:
            con.close()
    # Observationally identical output does not prove that a requested internal
    # alias rename happened. Require the requested producer interface as well.
    if task.is_interface_edit:
        producer = pc.units.get("regional_revenue")
        target &= bool(producer and "net_settled_rev" in producer.exported_symbols
                       and "rev_total" not in producer.exported_symbols)
    return bool(valid), bool(target), bool(preservation)


def evaluate(payload):
    candidate = payload["candidate"]
    fixture = payload["fixture"]
    if fixture["kind"] == "canitedit":
        import random
        import numpy as np
        random.seed(20261207)
        np.random.seed(20261207)
        from scopelock.pdg import extract_pdg
        try:
            ast.parse(candidate)
        except SyntaxError as exc:
            return {"status": "ok", "valid": False, "target_pass": False,
                    "preservation_pass": False, "joint_success": False, "error": str(exc)}
        preservation = None
        if fixture.get("eligible"):
            try:
                p0 = extract_pdg(fixture["original_source"], "python")
                pc = extract_pdg(candidate, "python")
                preservation = all(
                    u in pc.units and ast.dump(ast.parse(p0.units[u].source_text), include_attributes=False)
                    == ast.dump(ast.parse(pc.units[u].source_text), include_attributes=False)
                    for u in fixture.get("unchanged_units", []))
            except (SyntaxError, ValueError):
                preservation = False
        import importlib.util
        candidate_path = Path("/work/candidate.py")
        candidate_path.write_text(candidate)
        spec = importlib.util.spec_from_file_location("__candidate__", candidate_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["__candidate__"] = module
        ns = module.__dict__
        error, status, target = None, "ok", True
        try:
            spec.loader.exec_module(module)
            exec(compile(fixture["tests"], "tests.py", "exec"), ns)
        except ModuleNotFoundError as exc:
            target, status, error = False, "dependency_missing", str(exc)
        except BaseException as exc:
            target, error = False, type(exc).__name__ + ": " + str(exc)
        return {"status": status, "valid": True, "target_pass": target,
                "preservation_pass": preservation,
                "preservation_kind": "unchanged_unit_AST_proxy",
                "joint_success": target and preservation is True, "error": error}
    if fixture["kind"] == "legacy":
        from scopelock.benchmarks import build_benchmark_suite
        task = next(t for t in build_benchmark_suite(200) if t.task_id == fixture["legacy_task_id"])
        if task.domain == "sql":
            valid, target, preserved = strict_legacy_sql(task, candidate)
        else:
            valid, target, preserved = task.verify_fn(candidate)
            if task.domain == "iac":
                import hcl2
                try:
                    hcl2.loads(candidate)
                except Exception:
                    valid = False
        return {"status": "ok", "valid": bool(valid), "target_pass": bool(target),
                "preservation_pass": bool(preserved),
                "preservation_kind": "finite_domain_oracles",
                "joint_success": bool(valid and target and preserved)}
    if fixture["kind"] == "probe":
        ns = {}
        exec(candidate, ns)
        return {"status": "ok", "valid": True, "target_pass": True,
                "preservation_pass": True, "joint_success": True}
    raise ValueError("Unknown oracle kind: " + fixture["kind"])


if __name__ == "__main__":
    # Apply limits in the child, avoiding unsafe preexec_fn in a threaded parent.
    import resource
    timeout, memory_gib = float(sys.argv[2]), int(sys.argv[3])
    resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(timeout)), max(2, int(timeout) + 1)))
    cap = memory_gib * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    resource.setrlimit(resource.RLIMIT_FSIZE, (2 ** 20, 2 ** 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    payload = json.loads(Path(sys.argv[1]).read_text())
    with open("/work/candidate.log", "w") as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = evaluate(payload)
        except BaseException as exc:
            result = {"status": "worker_error", "joint_success": False,
                      "error": type(exc).__name__ + ": " + str(exc), "traceback": traceback.format_exc()[-4000:]}
    result["test_log"] = Path("/work/candidate.log").read_text(errors="replace")[-4000:]
    print("SCOPELOCK_ORACLE_RESULT=" + json.dumps(result, allow_nan=False))
