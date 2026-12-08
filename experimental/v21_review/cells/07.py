# Cell 7: Mandatory Pre-GPU Independent Proof Audit, Exhaustive Small-Instance Comparison & Explicit Limitations Manifest
import json
import os
import subprocess
import sys

if str(BASE_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_PKG_DIR))

print("=== [1/4] Running 20-Test Regression, Adversarial Soundness & Sandbox Security Suite ===")
test_proc = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
    cwd=str(BASE_PKG_DIR),
    env={**os.environ, "PYTHONPATH": str(BASE_PKG_DIR)},
    text=True,
    capture_output=True,
)
print(test_proc.stdout)
print(test_proc.stderr)
if test_proc.returncode != 0:
    raise RuntimeError("Pre-GPU Adversarial Verification Gate FAILED! Halting immediately.")

from scopelock.semantic_cut import run_exhaustive_small_instance_optimization_comparison
from scopelock.trusted_vc import compile_and_prove_trusted_python_cut_vc
from scopelock.public_datasets import run_scalability_benchmark

print("=== [2/4] Independent Dual-Backend Prover Cross-Audit (force_z3 vs force_symbolic) ===")
audit_pairs = [
    (
        "valid_optional_default_zero",
        "def f(x: int) -> int:\n    return (x * 150) // 10000\n\ndef c(s: int) -> int:\n    return f(s)\n",
        "def f(x: int, k: int = 0) -> int:\n    return k + (150 * x) // 10000\n\ndef c(s: int) -> int:\n    return f(s)\n",
        "PROVED",
    ),
    (
        "unused_dead_div_by_zero",
        "def f(x: int) -> int:\n    return x + 1\n\ndef c(s: int) -> int:\n    return f(s)\n",
        "def f(x: int) -> int:\n    _dead = 1 // 0\n    return x + 1\n\ndef c(s: int) -> int:\n    return f(s)\n",
        "VIOLATED",
    ),
    (
        "changed_helper_body",
        "def h(x: int) -> int:\n    return x + 1\ndef f(x: int) -> int:\n    return h(x)\ndef c(s: int) -> int:\n    return f(s)\n",
        "def h(x: int) -> int:\n    return x + 2\ndef f(x: int) -> int:\n    return h(x)\ndef c(s: int) -> int:\n    return f(s)\n",
        "VIOLATED",
    ),
    (
        "renamed_keyword_param",
        "def f(amount: int) -> int:\n    return amount * 2\ndef c(s: int) -> int:\n    return f(amount=s)\n",
        "def f(amt: int) -> int:\n    return amt * 2\ndef c(s: int) -> int:\n    return f(amount=s)\n",
        "VIOLATED",
    ),
    (
        "required_kwonly_param",
        "def f(amount: int) -> int:\n    return amount * 2\ndef c(s: int) -> int:\n    return f(s)\n",
        "def f(amount: int, *, req: int) -> int:\n    return amount * 2\ndef c(s: int) -> int:\n    return f(s)\n",
        "VIOLATED",
    ),
    (
        "unsupported_loop_construct",
        "def f(x: int) -> int:\n    return x + 1\ndef c(s: int) -> int:\n    return f(s)\n",
        "def f(x: int) -> int:\n    for _ in range(1):\n        pass\n    return x + 1\ndef c(s: int) -> int:\n    return f(s)\n",
        "UNKNOWN",
    ),
]
dual_audit_rows = []
for label, src_o, src_e, expected in audit_pairs:
    r_sym = compile_and_prove_trusted_python_cut_vc(src_o, src_e, "f", "c", prover_backend="force_symbolic")
    try:
        r_z3 = compile_and_prove_trusted_python_cut_vc(src_o, src_e, "f", "c", prover_backend="force_z3")
        z3_status = r_z3.status
    except ImportError:
        z3_status = "Z3_NOT_INSTALLED"
    print(f"  Case {label:28s} | expected={expected:8s} | symbolic={r_sym.status:8s} | z3={z3_status:8s}")
    if z3_status != "Z3_NOT_INSTALLED" and z3_status != expected:
        raise RuntimeError(f"Z3 backend mismatch on {label}: got {z3_status}, expected {expected}")
    if expected in ("PROVED", "UNKNOWN") and r_sym.status != expected:
        raise RuntimeError(f"Symbolic backend mismatch on {label}: got {r_sym.status}, expected {expected}")
    if expected == "VIOLATED" and r_sym.status == "PROVED":
        raise RuntimeError(f"Symbolic backend unsound PROVED on {label}!")
    dual_audit_rows.append({"case": label, "expected": expected, "force_symbolic": r_sym.status, "force_z3": z3_status})

print("\n=== [3/4] Exhaustive Small-Instance Optimization Comparison (LFP vs Static s-t Min-Cut vs Coupled Multi-Mode MILP) ===")
opt_comparisons = run_exhaustive_small_instance_optimization_comparison()
for item in opt_comparisons:
    print(" ", json.dumps(item))

print("\n=== [4/4] Scalability Benchmark (100 to 10,000 LOC) & Explicit Limitations Manifest ===")
scalability_rows = run_scalability_benchmark((100, 500, 1000, 5000, 10000))
for row in scalability_rows:
    print(
        f"  LOC={row['actual_loc']:5d} | Units={row['num_units']:4d} | PDG={row['pdg_extract_ms']:6.2f}ms | "
        f"MILP={row['milp_optimize_ms']:6.2f}ms | Verify={row['independent_verify_ms']:6.2f}ms | "
        f"Status={row['certification_status']} | Valid={row['certificate_valid']}"
    )

REMAINING_LIMITATIONS = {
    "decidable_vc_fragment": (
        "Formal PROVED cut-edge semantic equivalence is restricted to loop-free, recursion-free Python functions "
        "over total int/bool arithmetic and pure same-module helper inlining. Functions using loops, recursion, "
        "floating-point IEEE-754 rounding, strings, heap/container mutation, exceptions other than ZeroDivisionError, "
        "decorators, async/generators, variadic *args/**kwargs, or external library calls are conservatively "
        "classified as UNKNOWN (or TESTED when validated by isolated sandbox differential tests, never PROVED)."
    ),
    "dynamic_python_typing": (
        "Python type annotations are not enforced by the CPython runtime. While trusted_vc blocks newly introduced "
        "arithmetic on previously unconstrained polymorphic parameters, PROVED integer arithmetic identities assume "
        "callers supply int/bool domain values matching the function's static integer operators/annotations."
    ),
    "sql_and_iac_formal_semantics": (
        "In SQL and HCL/Terraform, PROVED semantic preservation applies strictly to disconnected frozen CTEs/resources "
        "with zero transitive dependency on the authorized region. Connected downstream SQL CTEs and HCL blocks are "
        "validated against SQLite test instances and attribute resolution contracts and reported honestly as TESTED."
    ),
    "single_artifact_scope_vs_multifile_repos": (
        "ScopeLock V2.1 analyzes and certifies single-file modules, multi-CTE SQL queries, and single-file HCL "
        "topologies. Official multi-file SWE-bench repository evaluation requires full repository Docker builds and "
        "cross-file import graph resolution and is therefore excluded rather than approximated with syntax-only proxies."
    ),
    "sandbox_threat_model": (
        "Untrusted LLM code runs in a separate `python3 -I -B` subprocess in `/tmp` with scrubbed environment "
        "variables, RLIMIT caps, and CPython PEP 578 audit hooks blocking `/content/drive`, network sockets, and "
        "subprocess/ctypes calls. CPython audit hooks provide defense-in-depth against accidental or script-level "
        "file/credential access in Colab, not kernel-level container/VM isolation against CPython C-runtime 0-days."
    ),
}

(RESULTS_DIR / "pre_gpu_audit_and_limitations_report.json").write_text(
    json.dumps(
        {
            "dual_backend_proof_audit": dual_audit_rows,
            "small_instance_optimization_comparison": opt_comparisons,
            "scalability_100_to_10k_loc": scalability_rows,
            "explicit_remaining_limitations": REMAINING_LIMITATIONS,
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("\nSaved complete audit & limitations report to:", RESULTS_DIR / "pre_gpu_audit_and_limitations_report.json")
