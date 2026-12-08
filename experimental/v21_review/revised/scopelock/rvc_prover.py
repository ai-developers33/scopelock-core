"""Cut-Edge Regression Verification Condition (RVC) Compiler & Isolated Differential Fallback (Audit Items 1, 2, 4, 11, 13).

Delegates all symbolic VC compilation and Z3/algebraic proof discharge directly to `trusted_vc.py`
so certificate obligations match the trusted PCC kernel 1-to-1, and executes all concrete fallback
counterexample probes exclusively inside `sandbox_runner.py` (zero in-process `exec()`).
"""

from __future__ import annotations
import ast
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .sandbox_runner import run_sandboxed_differential_batch
from .trusted_vc import (
    _get_cached_parsed_module,
    compile_and_prove_trusted_python_cut_vc,
    extract_consumer_call_projections,
)


@dataclass(frozen=True)
class CutEdgeRVCObligation:
    """Self-contained machine-checkable Regression Verification Condition for cut edge (u -> v)."""
    producer_unit: str
    consumer_unit: str
    domain: str
    legacy_arity: int
    call_projections: Tuple[str, ...]
    param_names: Tuple[str, ...]
    orig_symbolic_expr: str
    edit_legacy_symbolic_expr: str
    smtlib2_script: str
    status: str  # 'PROVED' | 'TESTED' | 'VIOLATED' | 'UNKNOWN'
    proof_engine: str
    counterexample_witness: Optional[Dict[str, object]] = None
    proved_scope: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "producer_unit": self.producer_unit,
            "consumer_unit": self.consumer_unit,
            "domain": self.domain,
            "legacy_arity": self.legacy_arity,
            "call_projections": list(self.call_projections),
            "param_names": list(self.param_names),
            "orig_symbolic_expr": self.orig_symbolic_expr,
            "edit_legacy_symbolic_expr": self.edit_legacy_symbolic_expr,
            "smtlib2_script": self.smtlib2_script,
            "status": self.status,
            "proof_engine": self.proof_engine,
            "counterexample_witness": self.counterexample_witness,
            "proved_scope": self.proved_scope,
        }


def compile_and_discharge_python_cut_rvc(
    orig_module_source: str,
    edit_module_source: str,
    producer_unit: str,
    consumer_unit: str,
    legacy_arity: int,
    prover_backend: str = "auto",
) -> CutEdgeRVCObligation:
    """Compile and prove/refute Cut-Edge RVC for Python boundary edge `(producer_unit -> consumer_unit)`."""
    orig_params: Tuple[str, ...] = ()
    try:
        _, ctx_o, _ = _get_cached_parsed_module(orig_module_source)
        fn_o = ctx_o.functions.get(producer_unit)
        if fn_o is not None:
            pos_all = [a.arg for a in getattr(fn_o.args, "posonlyargs", [])] + [a.arg for a in fn_o.args.args]
            orig_params = tuple(pos_all[:legacy_arity])
    except SyntaxError:
        pass

    trusted_res = compile_and_prove_trusted_python_cut_vc(
        orig_module_source=orig_module_source,
        edit_module_source=edit_module_source,
        producer_unit=producer_unit,
        consumer_unit=consumer_unit,
        prover_backend=prover_backend,
    )

    if trusted_res.status in ("PROVED", "VIOLATED"):
        return CutEdgeRVCObligation(
            producer_unit=producer_unit,
            consumer_unit=consumer_unit,
            domain="python",
            legacy_arity=legacy_arity,
            call_projections=trusted_res.call_projections,
            param_names=orig_params,
            orig_symbolic_expr=trusted_res.orig_summary,
            edit_legacy_symbolic_expr=trusted_res.edit_summary,
            smtlib2_script=trusted_res.smtlib2_v26_script,
            status=trusted_res.status,
            proof_engine=trusted_res.proof_engine,
            counterexample_witness=trusted_res.reason_or_witness,
            proved_scope=trusted_res.proved_scope,
        )

    # When `trusted_res.status == 'UNKNOWN'` (e.g. loops, strings, comprehensions), search for a concrete
    # counterexample inside the credential-scrubbed isolated child sandbox (NEVER upgrades to PROVED!).
    # Note: if consumer aliases/unpacks producer dynamically, keep status strictly UNKNOWN!
    if trusted_res.proof_engine in {"dynamic_or_first_class_reference", "argument_domain_not_established"}:
        # Integer-only fallback probes cannot establish an unknown or Boolean
        # actual argument domain, nor test its actual consumer interaction.
        return CutEdgeRVCObligation(
            producer_unit=producer_unit,
            consumer_unit=consumer_unit,
            domain="python",
            legacy_arity=legacy_arity,
            call_projections=trusted_res.call_projections,
            param_names=orig_params,
            orig_symbolic_expr="",
            edit_legacy_symbolic_expr="",
            smtlib2_script="",
            status="UNKNOWN",
            proof_engine=trusted_res.proof_engine,
            counterexample_witness=trusted_res.reason_or_witness,
        )

    try:
        tree_e = ast.parse(edit_module_source)
        cons_node = next(
            (n for n in tree_e.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == consumer_unit),
            None,
        )
        cons_src = ast.get_source_segment(edit_module_source, cons_node) if cons_node is not None else edit_module_source
        ref_mode, projs = extract_consumer_call_projections(cons_src or edit_module_source, producer_unit)
    except Exception:
        ref_mode, projs = "NONE", []

    test_scalars = [-100, -7, -1, 0, 1, 2, 10, 99, 500, 1000, 10000]
    calls_payload: List[Dict[str, object]] = []
    if ref_mode == "OK" and projs:
        for pr in projs:
            for sv in test_scalars[:7]:
                p_vals = [sv + j for j in range(pr.num_positional)]
                kw_vals = {k: sv + 1 for k in pr.keyword_names}
                calls_payload.append({"args": p_vals, "kwargs": kw_vals})
    else:
        for sv in test_scalars[:7]:
            calls_payload.append({"args": [sv + j for j in range(max(0, legacy_arity))], "kwargs": {}})

    ok_sbx, reports, sbx_err = run_sandboxed_differential_batch(
        orig_code=orig_module_source,
        edit_code=edit_module_source,
        items=[
            {
                "unit_id": producer_unit,
                "unit_kind": "function",
                "symbol": producer_unit,
                "exact_eq": True,
                "calls": calls_payload,
            }
        ],
    )
    if not ok_sbx:
        return CutEdgeRVCObligation(
            producer_unit=producer_unit,
            consumer_unit=consumer_unit,
            domain="python",
            legacy_arity=legacy_arity,
            call_projections=trusted_res.call_projections,
            param_names=orig_params,
            orig_symbolic_expr=trusted_res.orig_summary,
            edit_legacy_symbolic_expr=trusted_res.edit_summary,
            smtlib2_script=trusted_res.smtlib2_v26_script,
            status="VIOLATED" if "Module load error (edit)" in sbx_err else "UNKNOWN",
            proof_engine="sandbox_load_check",
            counterexample_witness={"detail": sbx_err},
        )

    rep = reports.get(producer_unit, {})
    st = str(rep.get("status", "UNKNOWN"))
    if st == "VIOLATED":
        return CutEdgeRVCObligation(
            producer_unit=producer_unit,
            consumer_unit=consumer_unit,
            domain="python",
            legacy_arity=legacy_arity,
            call_projections=trusted_res.call_projections,
            param_names=orig_params,
            orig_symbolic_expr=trusted_res.orig_summary,
            edit_legacy_symbolic_expr=trusted_res.edit_summary,
            smtlib2_script=trusted_res.smtlib2_v26_script,
            status="VIOLATED",
            proof_engine="sandbox_differential_counterexample",
            counterexample_witness=rep.get("cex"),
        )

    # Unsupported formal VC constructs that pass finite sandbox probes remain TESTED or UNKNOWN (NEVER PROVED!)
    return CutEdgeRVCObligation(
        producer_unit=producer_unit,
        consumer_unit=consumer_unit,
        domain="python",
        legacy_arity=legacy_arity,
        call_projections=trusted_res.call_projections,
        param_names=orig_params,
        orig_symbolic_expr=trusted_res.orig_summary,
        edit_legacy_symbolic_expr=trusted_res.edit_summary,
        smtlib2_script=trusted_res.smtlib2_v26_script,
        status="TESTED" if st == "TESTED" else "UNKNOWN",
        proof_engine=(
            f"sandbox_differential_tested(n={rep.get('tested_count', 0)};vc={trusted_res.proof_engine})"
            if st == "TESTED"
            else trusted_res.proof_engine
        ),
        counterexample_witness=None,
    )
