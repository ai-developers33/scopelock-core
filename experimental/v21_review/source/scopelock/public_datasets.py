"""Phase 8 & Phase 12: Public Benchmark Loaders, Held-Out vs Pre-Delivery Contract Separation & Scalability (Audit Items 9, 10, 11, 12).

Audit Remediation:
- Item 9: Removed the SWE-bench slice syntax/non-identity oracle completely. All public Python tasks come
  from official executable test benchmarks (`nuprl/CanItEdit` and `bigcode/humanevalpack` `HumanEvalFix`),
  with explicit dataset revision pinning (`PINNED_DATASET_REVISIONS`). Official SWE-bench multi-file repository
  success is NEVER claimed without the official Docker evaluation harness.
- Item 10: Every `EvaluationTask` strictly separates:
    * `pre_delivery_contract_fn`: Leak-free static/compile/smoke contract (zero held-out assertions, zero gold
      outputs) available uniformly across iterative methods.
    * `heldout_oracle_fn`: Held-out correctness test suite executed strictly ONCE post-hoc across all methods
      and NEVER exposed to ScopeLock's CEGAR loop or any baseline during generation.
- Item 11: All untrusted Python execution runs inside `sandbox_runner.py` (credential-scrubbed, isolated from
  Google Drive `/content/drive`, protected by `python3 -I` + `sys.addaudithook` + `rlimit`).
"""

from __future__ import annotations
import ast
import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from .certificates import IndependentCertificateVerifier, build_certificate
from .closure import compute_signature_adaptive_closure
from .pdg import extract_pdg
from .region_optimizer import CostObjective, RepairStrategy, solve_minimum_cost_region
from .sandbox_runner import run_sandboxed_python_unit_test


# Pinned Hugging Face Hub dataset commit revisions for bit-reproducible loading (Audit Item 12)
PINNED_DATASET_REVISIONS: Dict[str, str] = {
    "nuprl/CanItEdit": "01d28a3f28e7bebf2d06b5c4902247151b32797e",
    "bigcode/humanevalpack": "96e94fd0fb5fc2c3089a29f0fb65bd6775ad71b3",
}


@dataclass
class EvaluationTask:
    """Unified benchmark task record with strict separation between pre-delivery contract and held-out oracle."""
    task_id: str
    dataset_name: str
    dataset_revision: str
    domain: str  # 'python' | 'sql' | 'iac'
    split: str   # 'dev' | 'eval'
    is_derived_benchmark: bool
    license_id: str
    provenance_uri: str
    source_sha256: str
    original_source: str
    edit_instruction: str
    pre_delivery_contract_fn: Callable[[str], Tuple[bool, str]]  # Leak-free static/load smoke check ONLY
    heldout_oracle_fn: Callable[[str], Tuple[bool, str]]         # Sealed post-hoc evaluation test suite ONLY
    sql_db_builder: Optional[Callable[[], sqlite3.Connection]] = None
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def oracle_fn(self) -> Callable[[str], Tuple[bool, str]]:
        """Alias retained strictly for post-hoc final scoring compatibility."""
        return self.heldout_oracle_fn


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def run_isolated_python_test(candidate_code: str, test_harness_code: str, timeout_sec: float = 4.5) -> Tuple[bool, str]:
    """Execute candidate Python code + benchmark assertions inside the Drive-isolated child sandbox (Audit Item 11)."""
    return run_sandboxed_python_unit_test(candidate_code, test_harness_code, timeout_sec=timeout_sec)


def make_leakfree_python_pre_delivery_contract() -> Callable[[str], Tuple[bool, str]]:
    """Leak-free pre-delivery contract: checks syntax + clean module import in isolated sandbox (ZERO held-out tests)."""
    def _contract(cand_code: str) -> Tuple[bool, str]:
        try:
            ast.parse(cand_code)
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}"
        return run_sandboxed_python_unit_test(cand_code, "pass\n", timeout_sec=3.0)
    return _contract


def make_leakfree_sql_pre_delivery_contract(
    db_builder: Callable[[], sqlite3.Connection],
) -> Callable[[str], Tuple[bool, str]]:
    """Leak-free SQL pre-delivery contract: checks `EXPLAIN QUERY PLAN` schema validity without comparing gold rows."""
    def _contract(cand_sql: str) -> Tuple[bool, str]:
        conn = db_builder()
        try:
            conn.execute(f"EXPLAIN QUERY PLAN {cand_sql}")
            return True, "SQL_SCHEMA_VALID"
        except Exception as exc:
            return False, f"SQLiteSchemaError: {exc}"
        finally:
            conn.close()
    return _contract


def make_leakfree_iac_pre_delivery_contract() -> Callable[[str], Tuple[bool, str]]:
    """Leak-free IaC pre-delivery contract: checks HCL block grammar and internal interpolation resolution only."""
    def _contract(cand_iac: str) -> Tuple[bool, str]:
        try:
            pdg = extract_pdg(cand_iac, "iac")
            exported = {s for u in pdg.unit_order for s in pdg.units[u].exported_symbols}
            import re
            for u in pdg.unit_order:
                for m in re.finditer(r"\$\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}", pdg.units[u].source_text):
                    base = f"{m.group(1)}.{m.group(2)}"
                    full = f"{base}.{m.group(3)}"
                    if base in pdg.units and full not in exported:
                        return False, f"DanglingHCLInterpolation: {full}"
            return True, "HCL_SCHEMA_VALID"
        except Exception as exc:
            return False, f"HCLParseError: {exc}"
    return _contract


def _resilient_hf_load(
    repo_id: str,
    config: Optional[str],
    split: str,
    pinned_rev: Optional[str],
    jsonl_relpath: Optional[str] = None,
) -> Tuple[Iterable[Dict[str, Any]], str]:
    """Load public Hugging Face dataset with pinned commit revision and Parquet/JSONL fallback across datasets 2.x-4.x."""
    from datasets import load_dataset

    rev_to_try = [pinned_rev, None] if pinned_rev else [None]
    for rev in rev_to_try:
        try:
            kwargs: Dict[str, Any] = {"split": split}
            if rev:
                kwargs["revision"] = rev
            ds = load_dataset(repo_id, config, **kwargs) if config else load_dataset(repo_id, **kwargs)
            actual_rev = str(getattr(getattr(ds, "info", None), "version", None) or rev or "hf_default")
            return ds, (rev or actual_rev)
        except Exception:
            continue

    try:
        sub = f"{config}/{split}/*.parquet" if config else f"default/{split}/*.parquet"
        uri = f"hf://datasets/{repo_id}@refs/convert/parquet/{sub}"
        ds = load_dataset("parquet", data_files=uri, split="train")
        return ds, "refs/convert/parquet"
    except Exception:
        pass

    if jsonl_relpath:
        from huggingface_hub import hf_hub_download
        for rev in rev_to_try:
            try:
                p = hf_hub_download(repo_id=repo_id, filename=jsonl_relpath, repo_type="dataset", revision=rev)
                rows = [json.loads(ln) for ln in open(p, "r", encoding="utf-8") if ln.strip()]
                return rows, (rev or "hf_hub_jsonl")
            except Exception:
                continue

    raise RuntimeError(f"Unable to load public dataset {repo_id}")


def load_public_canitedit_tasks(max_tasks: int = 105) -> List[EvaluationTask]:
    """Load real public `nuprl/CanItEdit` tasks with official executable test suites and zero gold leakage."""
    pinned = PINNED_DATASET_REVISIONS.get("nuprl/CanItEdit")
    ds, used_rev = _resilient_hf_load("nuprl/CanItEdit", None, "test", pinned, jsonl_relpath="data/test.jsonl")

    tasks: List[EvaluationTask] = []
    seen_set: set = set()
    pre_contract = make_leakfree_python_pre_delivery_contract()

    for idx, row in enumerate(ds):
        before_code = str(row.get("before", "")).strip() + "\n"
        instr = str(row.get("instruction_descriptive") or row.get("instruction_lazy") or "").strip()
        tests_code = str(row.get("tests", "")).strip()
        if not before_code or not instr or not tests_code:
            continue
        try:
            pdg = extract_pdg(before_code, "python")
            if not pdg.unit_order:
                continue
        except Exception:
            continue

        dedup_key = _sha256(before_code + "||" + instr)
        if dedup_key in seen_set:
            continue
        seen_set.add(dedup_key)

        tid = f"canitedit_{row.get('id', idx)}"
        split = "dev" if len(tasks) < 10 else "eval"

        def _make_heldout(t_code: str) -> Callable[[str], Tuple[bool, str]]:
            return lambda cand: run_isolated_python_test(cand, t_code, timeout_sec=4.5)

        tasks.append(
            EvaluationTask(
                task_id=tid,
                dataset_name="CanItEdit (COLM 2024)",
                dataset_revision=used_rev,
                domain="python",
                split=split,
                is_derived_benchmark=False,
                license_id="CC-BY-4.0",
                provenance_uri="https://huggingface.co/datasets/nuprl/CanItEdit",
                source_sha256=dedup_key,
                original_source=before_code,
                edit_instruction=instr,
                pre_delivery_contract_fn=pre_contract,
                heldout_oracle_fn=_make_heldout(tests_code),
                metadata={"num_units": len(pdg.unit_order)},
            )
        )
        if len(tasks) >= max_tasks:
            break
    return tasks


def load_public_humanevalfix_python_tasks(max_tasks: int = 80) -> List[EvaluationTask]:
    """Load real public `bigcode/humanevalpack` (`HumanEvalFix` Python) bug-repair tasks with official unit tests.

    Replaces the non-executable SWE-bench slice syntax oracle (Audit Item 9) with 100% executable assertions.
    """
    pinned = PINNED_DATASET_REVISIONS.get("bigcode/humanevalpack")
    ds, used_rev = _resilient_hf_load(
        "bigcode/humanevalpack",
        "python",
        "test",
        pinned,
        jsonl_relpath="data/python/data/humanevalpack.jsonl",
    )

    tasks: List[EvaluationTask] = []
    seen_set: set = set()
    pre_contract = make_leakfree_python_pre_delivery_contract()

    for idx, row in enumerate(ds):
        tid_raw = str(row.get("task_id", idx)).replace("/", "_")
        decl = str(row.get("declaration", ""))
        buggy_body = str(row.get("buggy_solution", ""))
        imports = str(row.get("import", "")).strip()
        prefix = (imports + "\n\n" if imports else "") + decl
        before_code = (prefix + buggy_body).rstrip() + "\n"
        test_setup = str(row.get("test_setup", "")).strip()
        tests_code = ((test_setup + "\n") if test_setup else "") + str(row.get("test", "")).strip()
        instr = str(
            row.get("instruction")
            or f"Fix the bug in `{row.get('entry_point', '')}`:\n{row.get('docstring', '')}"
        ).strip()

        if not before_code.strip() or not instr or not tests_code:
            continue
        try:
            pdg = extract_pdg(before_code, "python")
            if not pdg.unit_order:
                continue
        except Exception:
            continue

        dedup_key = _sha256(before_code + "||" + instr)
        if dedup_key in seen_set:
            continue
        seen_set.add(dedup_key)

        split = "dev" if len(tasks) < 8 else "eval"

        def _make_heldout(t_code: str) -> Callable[[str], Tuple[bool, str]]:
            return lambda cand: run_isolated_python_test(cand, t_code, timeout_sec=4.5)

        tasks.append(
            EvaluationTask(
                task_id=f"humanevalfix_{tid_raw}",
                dataset_name="HumanEvalFix-Python (ICLR 2024)",
                dataset_revision=used_rev,
                domain="python",
                split=split,
                is_derived_benchmark=False,
                license_id="MIT",
                provenance_uri="https://huggingface.co/datasets/bigcode/humanevalpack",
                source_sha256=dedup_key,
                original_source=before_code,
                edit_instruction=instr,
                pre_delivery_contract_fn=pre_contract,
                heldout_oracle_fn=_make_heldout(tests_code),
                metadata={"num_units": len(pdg.unit_order), "bug_type": str(row.get("bug_type", ""))},
            )
        )
        if len(tasks) >= max_tasks:
            break
    return tasks


def build_industrial_and_derived_multidomain_suite(n_per_domain: int = 30) -> List[EvaluationTask]:
    """Construct executable multi-unit Python, SQLite Multi-CTE, and HCL/Terraform benchmarks (`is_derived_benchmark=True`).

    Strictly separates `pre_delivery_contract_fn` (leak-free syntax/schema validation) from `heldout_oracle_fn`
    (sealed post-hoc correctness test suite).
    """
    tasks: List[EvaluationTask] = []
    py_pre_contract = make_leakfree_python_pre_delivery_contract()
    iac_pre_contract = make_leakfree_iac_pre_delivery_contract()

    # 1. Python Multi-Unit Payment & Microservice Evolution Tasks
    for i in range(n_per_domain):
        fee_bps = 150 + (i % 7) * 25
        bonus_cents = 50 + (i % 5) * 25
        py_src = (
            "TAX_FLOOR_CENTS = 0\n\n"
            "def clamp_cents(raw_cents: int) -> int:\n"
            "    return max(TAX_FLOOR_CENTS, int(raw_cents))\n\n"
            f"def compute_fee_cents(amount_cents: int) -> int:\n"
            f"    clean = clamp_cents(amount_cents)\n"
            f"    return (clean * {fee_bps}) // 10000\n\n"
            "def checkout_web_invoice(subtotal: int) -> int:\n"
            "    return clamp_cents(subtotal) + compute_fee_cents(subtotal)\n\n"
            "def checkout_mobile_invoice(subtotal: int) -> int:\n"
            "    return clamp_cents(subtotal) + compute_fee_cents(subtotal) + 10\n\n"
            "def checkout_batch_settlement(subtotal: int) -> int:\n"
            "    return clamp_cents(subtotal) + compute_fee_cents(subtotal) * 2\n\n"
            "def compute_loyalty_tier(points: int) -> str:\n"
            "    return 'gold' if points >= 1000 else 'standard'\n"
        )
        mode = i % 3
        if mode == 0:
            instr = (
                f"Extend `compute_fee_cents` to accept an optional parameter `surcharge_cents: int = 0` "
                f"(defaulting to 0 so all existing 1-argument callers remain strictly backward-compatible) "
                f"and add `surcharge_cents` to its returned fee. Leave `compute_loyalty_tier` unchanged."
            )
            test_code = (
                f"assert compute_fee_cents(10000) == (10000 * {fee_bps}) // 10000\n"
                f"assert compute_fee_cents(10000, {bonus_cents}) == (10000 * {fee_bps}) // 10000 + {bonus_cents}\n"
                f"assert checkout_web_invoice(10000) == 10000 + (10000 * {fee_bps}) // 10000\n"
                f"assert checkout_mobile_invoice(10000) == 10000 + (10000 * {fee_bps}) // 10000 + 10\n"
                f"assert compute_loyalty_tier(1200) == 'gold' and compute_loyalty_tier(500) == 'standard'\n"
            )
        elif mode == 1:
            instr = (
                f"Modify `compute_fee_cents(amount_cents: int, cross_border: bool)` so `cross_border` is a required "
                f"second positional argument (no default value), adding `{bonus_cents}` cents when `cross_border` is True, "
                f"and update all callers (`checkout_web_invoice`, `checkout_mobile_invoice`, `checkout_batch_settlement`) "
                f"to pass `False` for domestic checkout."
            )
            test_code = (
                f"assert compute_fee_cents(10000, True) == (10000 * {fee_bps}) // 10000 + {bonus_cents}\n"
                f"assert compute_fee_cents(10000, False) == (10000 * {fee_bps}) // 10000\n"
                f"assert checkout_web_invoice(10000) == 10000 + (10000 * {fee_bps}) // 10000\n"
                f"assert compute_loyalty_tier(1000) == 'gold'\n"
            )
        else:
            new_bps = fee_bps + 50
            instr = (
                f"Update the fee rate inside `compute_fee_cents` from `{fee_bps}` basis points to `{new_bps}` "
                f"basis points without altering its function signature or modifying `compute_loyalty_tier`."
            )
            test_code = (
                f"assert compute_fee_cents(20000) == (20000 * {new_bps}) // 10000\n"
                f"assert compute_loyalty_tier(999) == 'standard' and compute_loyalty_tier(1000) == 'gold'\n"
            )

        def _make_py_heldout(tc: str) -> Callable[[str], Tuple[bool, str]]:
            return lambda cand: run_isolated_python_test(cand, tc, timeout_sec=3.5)

        tasks.append(
            EvaluationTask(
                task_id=f"ind_python_{i:03d}",
                dataset_name="ScopeLock-Industrial-Python (Derived)",
                dataset_revision="scopelock.v2.1.derived",
                domain="python",
                split="dev" if i < 5 else "eval",
                is_derived_benchmark=True,
                license_id="MIT",
                provenance_uri="scopelock_v2://industrial/payment_service_evolution",
                source_sha256=_sha256(py_src + instr),
                original_source=py_src,
                edit_instruction=instr,
                pre_delivery_contract_fn=py_pre_contract,
                heldout_oracle_fn=_make_py_heldout(test_code),
                metadata={"scenario_mode": mode},
            )
        )

    # 2. Derived Spider-Style Relational SQLite Multi-CTE Tasks
    def _build_ledger_db() -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE orders (order_id INT, region TEXT, status TEXT, amount REAL, customer_id INT);")
        conn.execute("CREATE TABLE customers (customer_id INT, segment TEXT);")
        rows = [
            (1, "NA", "SETTLED", 120.0, 101),
            (2, "NA", "SETTLED", 450.0, 102),
            (3, "EU", "SETTLED", 800.0, 103),
            (4, "EU", "REFUNDED", 300.0, 103),
            (5, "APAC", "SETTLED", 60.0, 104),
        ]
        conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?);", rows)
        conn.executemany("INSERT INTO customers VALUES (?, ?);", [(101, "SMB"), (102, "ENT"), (103, "ENT"), (104, "SMB")])
        return conn

    sql_pre_contract = make_leakfree_sql_pre_delivery_contract(_build_ledger_db)

    for i in range(n_per_domain):
        min_amt = 50 + (i % 5) * 20
        sql_src = (
            "WITH settled_orders AS (\n"
            f"    SELECT order_id, region, amount AS gross_amount, customer_id\n"
            f"    FROM orders WHERE status = 'SETTLED' AND amount >= {min_amt}\n"
            "),\n"
            "regional_totals AS (\n"
            "    SELECT region, SUM(gross_amount) AS region_rev, COUNT(*) AS order_cnt\n"
            "    FROM settled_orders GROUP BY region\n"
            "),\n"
            "ent_customers AS (\n"
            "    SELECT customer_id, segment FROM customers WHERE segment = 'ENT'\n"
            ")\n"
            "SELECT region, region_rev, order_cnt FROM regional_totals ORDER BY region;\n"
        )
        if i % 2 == 0:
            new_min = min_amt + 100
            instr = (
                f"In `settled_orders`, raise the minimum settled amount filter from `{min_amt}` to `{new_min}` "
                f"while keeping its projected column names and `ent_customers` unchanged."
            )
            gold_q = sql_src.replace(f"amount >= {min_amt}", f"amount >= {new_min}")
        else:
            instr = (
                "Rename the projected column `gross_amount` in `settled_orders` to `settled_amount` "
                "and update downstream CTE `regional_totals` to aggregate `settled_amount`, leaving `ent_customers` untouched."
            )
            gold_q = sql_src.replace("gross_amount", "settled_amount")

        def _make_sql_heldout(expected_sql: str) -> Callable[[str], Tuple[bool, str]]:
            def _check_sql(cand_sql: str) -> Tuple[bool, str]:
                conn = _build_ledger_db()
                try:
                    exp_rows = conn.execute(expected_sql).fetchall()
                    got_rows = conn.execute(cand_sql).fetchall()
                    if exp_rows == got_rows:
                        return True, "PASS"
                    return False, f"SQL result mismatch: got {got_rows} vs expected {exp_rows}"
                except Exception as exc:
                    return False, f"SQLiteError: {exc}"
                finally:
                    conn.close()
            return _check_sql

        tasks.append(
            EvaluationTask(
                task_id=f"derived_sql_{i:03d}",
                dataset_name="Spider-Style-SQLite-CTE-Edit (Derived)",
                dataset_revision="scopelock.v2.1.derived",
                domain="sql",
                split="dev" if i < 5 else "eval",
                is_derived_benchmark=True,
                license_id="CC-BY-SA-4.0",
                provenance_uri="scopelock_v2://derived/spider_cte_lineage",
                source_sha256=_sha256(sql_src + instr),
                original_source=sql_src,
                edit_instruction=instr,
                pre_delivery_contract_fn=sql_pre_contract,
                heldout_oracle_fn=_make_sql_heldout(gold_q),
                sql_db_builder=_build_ledger_db,
            )
        )

    # 3. Derived Public-Pattern Terraform/HCL Infrastructure Suite
    for i in range(n_per_domain):
        old_port = 8080 + (i % 6)
        new_port = 9443 + (i % 6)
        iac_src = (
            'resource "aws_kms_key" "vault_kms" {\n'
            '  deletion_window_in_days = 30\n'
            '  enable_key_rotation = true\n'
            '}\n\n'
            'resource "aws_security_group" "service_sg" {\n'
            f'  ingress_port = {old_port}\n'
            '  cidr_blocks = "10.0.0.0/16"\n'
            '}\n\n'
            'resource "aws_ecs_service" "billing_worker" {\n'
            '  kms_key_id = "${aws_kms_key.vault_kms.enable_key_rotation}"\n'
            '  container_port = "${aws_security_group.service_sg.ingress_port}"\n'
            '}\n\n'
            'resource "aws_cloudwatch_log_group" "audit_trail" {\n'
            '  retention_in_days = 365\n'
            '}\n'
        )
        if i % 2 == 0:
            instr = (
                f"Update `ingress_port` in `aws_security_group.service_sg` from `{old_port}` to `{new_port}` "
                f"without changing attribute names or touching `aws_kms_key.vault_kms` and `aws_cloudwatch_log_group.audit_trail`."
            )
            req_substr = f"ingress_port = {new_port}"
        else:
            instr = (
                f"Rename attribute `ingress_port` in `aws_security_group.service_sg` to `tls_ingress_port` "
                f"with value `{new_port}`, and update `aws_ecs_service.billing_worker` to reference "
                f"`${{aws_security_group.service_sg.tls_ingress_port}}`, preserving KMS and audit log resources."
            )
            req_substr = f"tls_ingress_port = {new_port}"

        def _make_iac_heldout(must_have: str, require_ref_update: bool) -> Callable[[str], Tuple[bool, str]]:
            def _check_iac(cand_iac: str) -> Tuple[bool, str]:
                try:
                    extract_pdg(cand_iac, "iac")
                except Exception as exc:
                    return False, f"HCLParseError: {exc}"
                if must_have not in cand_iac:
                    return False, f"Missing required HCL setting '{must_have}'"
                if require_ref_update and "${aws_security_group.service_sg.tls_ingress_port}" not in cand_iac:
                    return False, "Downstream ECS interpolation not updated to tls_ingress_port"
                if "enable_key_rotation = true" not in cand_iac or "retention_in_days = 365" not in cand_iac:
                    return False, "Security KMS rotation or 365-day audit retention invariant violated"
                return True, "PASS"
            return _check_iac

        tasks.append(
            EvaluationTask(
                task_id=f"derived_iac_{i:03d}",
                dataset_name="Public-Pattern-Terraform-HCL (Derived)",
                dataset_revision="scopelock.v2.1.derived",
                domain="iac",
                split="dev" if i < 5 else "eval",
                is_derived_benchmark=True,
                license_id="MPL-2.0",
                provenance_uri="scopelock_v2://derived/terraform_aws_microservices",
                source_sha256=_sha256(iac_src + instr),
                original_source=iac_src,
                edit_instruction=instr,
                pre_delivery_contract_fn=iac_pre_contract,
                heldout_oracle_fn=_make_iac_heldout(req_substr, i % 2 == 1),
            )
        )

    return tasks


def generate_scalability_artifact(target_loc: int, chain_depth: int = 4) -> Tuple[str, str]:
    """Generate a valid multi-function Python service artifact of approximately `target_loc` lines."""
    lines_per_fn = 9
    n_funcs = max(chain_depth + 2, (target_loc // lines_per_fn) + 1)
    blocks: List[str] = ["GLOBAL_VERSION = 2\n"]

    for i in range(n_funcs):
        if i == 0:
            call_expr = "x + GLOBAL_VERSION"
        elif i < chain_depth:
            call_expr = f"service_stage_{i - 1}(x) + {i}"
        else:
            dep_idx = (i % 3)
            call_expr = f"service_stage_{dep_idx}(x)" if i % 5 == 0 else f"x * {(i % 7) + 1}"

        fn_block = (
            f"def service_stage_{i}(x: int) -> int:\n"
            f"    \"\"\"Stage {i} deterministic processing node.\"\"\"\n"
            f"    acc = {call_expr}\n"
            f"    step1 = acc + 1\n"
            f"    step2 = step1 - 1\n"
            f"    if step2 < 0:\n"
            f"        return 0\n"
            f"    return step2\n"
        )
        blocks.append(fn_block)

    full_src = "\n".join(blocks)
    prompt = (
        "Extend `service_stage_0` to accept an optional parameter `offset: int = 0` "
        "and add `offset` to its returned value while preserving backward compatibility for callers."
    )
    return full_src, prompt


def run_scalability_benchmark(loc_targets: Tuple[int, ...] = (100, 500, 1000, 5000, 10000)) -> List[Dict[str, object]]:
    """Measure PDG extraction, Coupled Multi-Mode MILP optimization, and zero-trust PCC verification up to 10,000 LOC."""
    from .adaptive_closure import AdaptiveEditResult
    from .semantic_contracts import verify_three_level_preservation

    records: List[Dict[str, object]] = []
    verifier = IndependentCertificateVerifier()

    for loc in loc_targets:
        src, prompt = generate_scalability_artifact(loc, chain_depth=5)
        actual_loc = len(src.splitlines())

        t0 = time.perf_counter()
        pdg = extract_pdg(src, "python")
        t_pdg_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        attr = compute_signature_adaptive_closure(prompt, pdg)
        sel_R, strats, min_ev = solve_minimum_cost_region(
            pdg=pdg,
            mandatory_seeds=attr.seed_units,
            interface_mutating_seeds=attr.interface_mutating_units,
            prompt_edit=prompt,
            objective=CostObjective.SOURCE_TOKENS,
            allow_level_b_alternatives=True,
        )
        t_opt_ms = (time.perf_counter() - t1) * 1000.0

        u0 = pdg.units["service_stage_0"]
        updated_u0 = u0.source_text.replace(
            "def service_stage_0(x: int) -> int:",
            "def service_stage_0(x: int, offset: int = 0) -> int:",
        ).replace("return step2", "return step2 + offset")
        edited_src = src[: u0.start_char] + updated_u0 + src[u0.end_char :]

        t2 = time.perf_counter()
        vrep = verify_three_level_preservation(
            orig_source=src,
            edited_source=edited_src,
            domain="python",
            authorized_region=sel_R,
            interface_locked_units=set(strats.keys()),
            adapter_units={u for u, st in strats.items() if st == RepairStrategy.COMPATIBLE_ADAPTER},
        )
        edit_res = AdaptiveEditResult(
            status="CERTIFIED",
            edited_source=edited_src,
            initial_region=sel_R,
            final_region=sel_R,
            chosen_strategies=strats,
            minimality_evidence=min_ev,
            verification_report=vrep,
            task_oracle_passed=True,
            task_oracle_message="PASS",
            iterations_used=1,
        )
        cert = build_certificate(src, prompt, "python", edit_res)
        t_cert_gen_ms = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        verdict = verifier.verify(src, edited_src, prompt, cert.to_dict())
        t_verify_ms = (time.perf_counter() - t3) * 1000.0

        records.append(
            {
                "target_loc": loc,
                "actual_loc": actual_loc,
                "num_units": len(pdg.unit_order),
                "num_edges": len(pdg.edges),
                "selected_units_level_b": len(sel_R),
                "level_b_cost": round(min_ev.achieved_cost, 2),
                "conservative_lfp_cost": round(min_ev.conservative_lfp_cost, 2),
                "pdg_extract_ms": round(t_pdg_ms, 2),
                "milp_optimize_ms": round(t_opt_ms, 2),
                "cert_build_ms": round(t_cert_gen_ms, 2),
                "independent_verify_ms": round(t_verify_ms, 2),
                "certificate_valid": verdict.valid,
                "certification_status": verdict.recomputed_status,
            }
        )
    return records
