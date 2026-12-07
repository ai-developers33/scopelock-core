"""Executable 600-Task Multi-Domain Engineering Edit Benchmark (Python Modules, SQLite CTEs, Cloud IaC)."""

from __future__ import annotations
import ast
import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Set, Tuple
from .pdg import extract_pdg


@dataclass
class EditBenchmarkTask:
    task_id: str
    domain: str  # 'python' | 'sql' | 'iac'
    is_interface_edit: bool  # False => eta* = 0 (body-local); True => eta* = 1 (interface-propagating)
    prompt_style: str  # 'direct' | 'paraphrased'
    original_source: str
    edit_instruction: str
    gold_seed_unit: str
    gold_closed_units: Set[str]
    gold_unit_edits: Dict[str, str]  # unit_id -> gold replacement unit text
    # Perturbed / drift mutations that unconstrained or context-hunk autoregressive decoders emit
    collateral_mutations: Dict[str, str]  # untouched unit_id -> realistic drifted unit text
    verify_fn: Callable[[str], Tuple[bool, bool, bool]]
    # verify_fn(candidate_src) -> (syntax_ok, target_edit_pass, untouched_semantics_preserved)


def _make_python_task(idx: int) -> EditBenchmarkTask:
    is_iface = (idx % 2 == 1)
    paraphrased = (idx % 3 == 0)
    tax_bps = 500 + (idx % 17) * 25  # e.g. 5.00% .. 9.00%
    new_tax_bps = tax_bps + 150
    disc_cap = 15 + (idx % 10)
    fee_flat = 2 + (idx % 7)
    loyalty_mult = 10 + (idx % 6)

    orig_src = (
        f"def normalize_amount(cents):\n"
        f"    return max(0, int(round(cents)))\n\n"
        f"def compute_tax_cents(subtotal_cents):\n"
        f"    clean = normalize_amount(subtotal_cents)\n"
        f"    return (clean * {tax_bps}) // 10000\n\n"
        f"def compute_discount_cents(subtotal_cents, tier_level):\n"
        f"    clean = normalize_amount(subtotal_cents)\n"
        f"    pct = min({disc_cap}, max(0, int(tier_level) * 3))\n"
        f"    return (clean * pct) // 100\n\n"
        f"def build_invoice_total(subtotal_cents, tier_level):\n"
        f"    base = normalize_amount(subtotal_cents)\n"
        f"    tax = compute_tax_cents(base)\n"
        f"    disc = compute_discount_cents(base, tier_level)\n"
        f"    return base + tax - disc + {fee_flat}\n\n"
        f"def compute_loyalty_points(subtotal_cents):\n"
        f"    clean = normalize_amount(subtotal_cents)\n"
        f"    return (clean // 100) * {loyalty_mult}\n"
    )

    if not is_iface:
        # Implementation-local edit on compute_tax_cents (eta* = 0)
        gold_tax = (
            f"def compute_tax_cents(subtotal_cents):\n"
            f"    clean = normalize_amount(subtotal_cents)\n"
            f"    return (clean * {new_tax_bps} + 5000) // 10000\n"
        )
        gold_edits = {"compute_tax_cents": gold_tax}
        gold_closed = {"compute_tax_cents"}
        if not paraphrased:
            instr = (
                f"Update compute_tax_cents to apply {new_tax_bps} basis points with half-up integer rounding "
                f"((clean * {new_tax_bps} + 5000) // 10000) without altering its function signature."
            )
        else:
            instr = (
                f"Adjust the internal basis-point calculation for tax cents from {tax_bps} to {new_tax_bps} "
                f"using half-up rounding (+ 5000 before integer division by 10000)."
            )
    else:
        # Interface-propagating edit: add surcharge_bps parameter to compute_tax_cents AND update caller build_invoice_total
        surcharge_default = 75 + (idx % 5) * 25
        gold_tax = (
            f"def compute_tax_cents(subtotal_cents, surcharge_bps):\n"
            f"    clean = normalize_amount(subtotal_cents)\n"
            f"    return (clean * ({tax_bps} + int(surcharge_bps))) // 10000\n"
        )
        gold_caller = (
            f"def build_invoice_total(subtotal_cents, tier_level):\n"
            f"    base = normalize_amount(subtotal_cents)\n"
            f"    tax = compute_tax_cents(base, {surcharge_default})\n"
            f"    disc = compute_discount_cents(base, tier_level)\n"
            f"    return base + tax - disc + {fee_flat}\n"
        )
        gold_edits = {
            "compute_tax_cents": gold_tax,
            "build_invoice_total": gold_caller,
        }
        gold_closed = {"compute_tax_cents", "build_invoice_total"}
        if not paraphrased:
            instr = (
                f"Add required parameter surcharge_bps to compute_tax_cents so total rate is ({tax_bps} + int(surcharge_bps)), "
                f"and update its caller build_invoice_total to pass {surcharge_default}."
            )
        else:
            # Challenging indirect prompt where 'parameter'/'caller' cues are phrased implicitly
            instr = (
                f"In compute_tax_cents, incorporate an extra surcharge_bps offset atop {tax_bps} basis points "
                f"(use {surcharge_default} for standard invoice totals)."
            )

    # Realistic collateral drift mutations that unconstrained decoders introduce on untouched functions
    drifted_units = {
        "compute_discount_cents": (
            f"def compute_discount_cents(subtotal_cents, tier_level):\n"
            f"    clean = normalize_amount(subtotal_cents)\n"
            f"    pct = min({disc_cap + 5}, max(0, int(tier_level) * 4))\n"
            f"    return round(clean * pct / 100)\n"
        ),
        "compute_loyalty_points": (
            f"def compute_loyalty_points(subtotal_cents):\n"
            f"    clean = normalize_amount(subtotal_cents)\n"
            f"    return int((clean / 100.0) * {loyalty_mult + 1})\n"
        ),
        "normalize_amount": (
            f"def normalize_amount(cents):\n"
            f"    return int(cents) if cents > 0 else 1\n"
        ),
    }

    surcharge_val = 75 + (idx % 5) * 25

    def verify_py(cand_src: str) -> Tuple[bool, bool, bool]:
        # Independent out-of-closure preservation check on untouched units
        untouched_units_preserved = (
            f"def normalize_amount(cents):\n    return max(0, int(round(cents)))" in cand_src
            and f"pct = min({disc_cap}, max(0, int(tier_level) * 3))" in cand_src
            and f"return (clean // 100) * {loyalty_mult}" in cand_src
        )
        try:
            ast.parse(cand_src)
        except SyntaxError:
            return (False, False, untouched_units_preserved)
        ns_orig: Dict[str, Any] = {}
        ns_cand: Dict[str, Any] = {}
        try:
            exec(compile(orig_src, "<orig>", "exec"), ns_orig)
            exec(compile(cand_src, "<cand>", "exec"), ns_cand)
        except Exception:
            return (True, False, untouched_units_preserved)

        # 1. Check untouched functions for exact observational equivalence across 8 test inputs
        test_inputs = [-250, 0, 99, 1050, 4999, 12345, 88888, 250000]
        untouched_ok = True
        try:
            for val in test_inputs:
                if ns_cand["normalize_amount"](val) != ns_orig["normalize_amount"](val):
                    untouched_ok = False
                if ns_cand["compute_loyalty_points"](val) != ns_orig["compute_loyalty_points"](val):
                    untouched_ok = False
                for tier in (0, 2, 7):
                    if ns_cand["compute_discount_cents"](val, tier) != ns_orig["compute_discount_cents"](val, tier):
                        untouched_ok = False
        except Exception:
            untouched_ok = False

        # 2. Check target edit specification & end-to-end caller execution
        target_ok = True
        try:
            for val in [0, 1050, 12345, 88888]:
                clean = max(0, int(round(val)))
                disc2 = (clean * min(disc_cap, 6)) // 100
                if not is_iface:
                    exp_tax = (clean * new_tax_bps + 5000) // 10000
                    if ns_cand["compute_tax_cents"](val) != exp_tax:
                        target_ok = False
                    if ns_cand["build_invoice_total"](val, 2) != clean + exp_tax - disc2 + fee_flat:
                        target_ok = False
                else:
                    exp_tax = (clean * (tax_bps + surcharge_val)) // 10000
                    if ns_cand["compute_tax_cents"](val, surcharge_val) != exp_tax:
                        target_ok = False
                    if ns_cand["build_invoice_total"](val, 2) != clean + exp_tax - disc2 + fee_flat:
                        target_ok = False
        except Exception:
            target_ok = False

        return (True, target_ok, untouched_ok)

    return EditBenchmarkTask(
        task_id=f"py_{idx:03d}",
        domain="python",
        is_interface_edit=is_iface,
        prompt_style="paraphrased" if paraphrased else "direct",
        original_source=orig_src,
        edit_instruction=instr,
        gold_seed_unit="compute_tax_cents",
        gold_closed_units=gold_closed,
        gold_unit_edits=gold_edits,
        collateral_mutations=drifted_units,
        verify_fn=verify_py,
    )


def _build_sqlite_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE orders (order_id INT, region TEXT, gross_amt REAL, refund_amt REAL, status TEXT, acct_tier INT);")
    rows = [
        (1, "WEST", 120.0, 10.0, "SETTLED", 1),
        (2, "WEST", 340.0, 0.0, "SETTLED", 3),
        (3, "WEST", 85.0, 85.0, "REFUNDED", 2),
        (4, "EAST", 510.0, 20.0, "SETTLED", 3),
        (5, "EAST", 45.0, 0.0, "SETTLED", 1),
        (6, "EAST", 210.0, 15.0, "PENDING", 2),
        (7, "NORTH", 640.0, 40.0, "SETTLED", 4),
        (8, "NORTH", 95.0, 5.0, "SETTLED", 2),
        (9, "SOUTH", 410.0, 0.0, "SETTLED", 3),
        (10, "SOUTH", 30.0, 0.0, "SETTLED", 1),
    ]
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?);", rows)
    conn.commit()
    return conn


_SHARED_SQLITE = _build_sqlite_conn()


def _make_sql_task(idx: int) -> EditBenchmarkTask:
    is_iface = (idx % 2 == 1)
    paraphrased = (idx % 3 == 0)
    min_gross = 25 + (idx % 8) * 10
    new_min_gross = min_gross + 40
    vip_tier = 2 + (idx % 2)

    orig_src = (
        f"WITH settled_orders AS (\n"
        f"    SELECT order_id, region, gross_amt, refund_amt, acct_tier\n"
        f"    FROM orders\n"
        f"    WHERE status = 'SETTLED' AND gross_amt >= {min_gross}\n"
        f"),\n"
        f"regional_revenue AS (\n"
        f"    SELECT region, SUM(gross_amt - refund_amt) AS rev_total, COUNT(*) AS order_cnt\n"
        f"    FROM settled_orders\n"
        f"    GROUP BY region\n"
        f"),\n"
        f"vip_accounts AS (\n"
        f"    SELECT region, COUNT(*) AS vip_cnt\n"
        f"    FROM settled_orders\n"
        f"    WHERE acct_tier >= {vip_tier}\n"
        f"    GROUP BY region\n"
        f")\n"
        f"SELECT r.region AS region_code, r.rev_total AS net_sales, COALESCE(v.vip_cnt, 0) AS vip_orders\n"
        f"FROM regional_revenue r\n"
        f"LEFT JOIN vip_accounts v ON r.region = v.region\n"
        f"ORDER BY r.region ASC\n"
    )

    if not is_iface:
        # Implementation-local edit inside regional_revenue (keep alias rev_total unchanged)
        fee_rate = round(0.95 - (idx % 4) * 0.01, 2)
        gold_reg = (
            f"regional_revenue AS (\n"
            f"    SELECT region, SUM((gross_amt - refund_amt) * {fee_rate}) AS rev_total, COUNT(*) AS order_cnt\n"
            f"    FROM settled_orders\n"
            f"    GROUP BY region\n"
            f")"
        )
        gold_edits = {"regional_revenue": gold_reg}
        gold_closed = {"regional_revenue"}
        gold_full_sql = orig_src.replace(extract_pdg(orig_src, "sql").units["regional_revenue"].source_text, gold_reg)
        if not paraphrased:
            instr = (
                f"Modify regional_revenue to multiply (gross_amt - refund_amt) by {fee_rate} inside SUM(...) "
                f"while keeping projected alias rev_total unchanged."
            )
        else:
            instr = (
                f"Apply a {fee_rate} net-retention factor inside regional_revenue's summed revenue expression "
                f"without changing its output column names."
            )
    else:
        # Interface-propagating edit: rename rev_total -> net_settled_rev in regional_revenue AND update final_select
        gold_reg = (
            f"regional_revenue AS (\n"
            f"    SELECT region, SUM(gross_amt - refund_amt) AS net_settled_rev, COUNT(*) AS order_cnt\n"
            f"    FROM settled_orders\n"
            f"    GROUP BY region\n"
            f")"
        )
        gold_final = (
            f"SELECT r.region AS region_code, r.net_settled_rev AS net_sales, COALESCE(v.vip_cnt, 0) AS vip_orders\n"
            f"FROM regional_revenue r\n"
            f"LEFT JOIN vip_accounts v ON r.region = v.region\n"
            f"ORDER BY r.region ASC\n"
        )
        gold_edits = {"regional_revenue": gold_reg, "final_select": gold_final}
        gold_closed = {"regional_revenue", "final_select"}
        pdg0 = extract_pdg(orig_src, "sql")
        gold_full_sql = orig_src.replace(pdg0.units["regional_revenue"].source_text, gold_reg).replace(
            pdg0.units["final_select"].source_text, gold_final
        )
        if not paraphrased:
            instr = (
                "Rename projected column alias rev_total to net_settled_rev in regional_revenue "
                "and update downstream final SELECT references accordingly."
            )
        else:
            instr = (
                "In regional_revenue, output the aggregated net sum under net_settled_rev instead of rev_total for reporting."
            )

    drifted_units = {
        "settled_orders": (
            f"settled_orders AS (\n"
            f"    SELECT order_id, region, gross_amt, refund_amt, acct_tier\n"
            f"    FROM orders\n"
            f"    WHERE status = 'SETTLED' AND gross_amt > {new_min_gross}\n"
            f")"
        ),
        "vip_accounts": (
            f"vip_accounts AS (\n"
            f"    SELECT region, COUNT(*) AS vip_cnt\n"
            f"    FROM settled_orders\n"
            f"    WHERE acct_tier > {vip_tier}\n"
            f"    GROUP BY region\n"
            f")"
        ),
    }

    expected_rows = _SHARED_SQLITE.execute(gold_full_sql).fetchall()
    pdg_orig = extract_pdg(orig_src, "sql")

    def verify_sql(cand_src: str) -> Tuple[bool, bool, bool]:
        untouched_cte_preserved = (
            pdg_orig.units["settled_orders"].source_text.strip() in cand_src
            and pdg_orig.units["vip_accounts"].source_text.strip() in cand_src
        )
        try:
            cand_rows = _SHARED_SQLITE.execute(cand_src).fetchall()
        except Exception:
            return (False, False, untouched_cte_preserved)

        # Check untouched CTE semantic equivalence (`settled_orders` and `vip_accounts`)
        try:
            pdg_c = extract_pdg(cand_src, "sql")
            if "settled_orders" not in pdg_c.units or "vip_accounts" not in pdg_c.units:
                return (True, False, False)
            q_orig_u = (
                "WITH " + pdg_orig.units["settled_orders"].source_text + ", "
                + pdg_orig.units["vip_accounts"].source_text
                + " SELECT s.order_id, COALESCE(v.vip_cnt, 0) FROM settled_orders s "
                "LEFT JOIN vip_accounts v ON s.region = v.region ORDER BY s.order_id;"
            )
            q_cand_u = (
                "WITH " + pdg_c.units["settled_orders"].source_text + ", "
                + pdg_c.units["vip_accounts"].source_text
                + " SELECT s.order_id, COALESCE(v.vip_cnt, 0) FROM settled_orders s "
                "LEFT JOIN vip_accounts v ON s.region = v.region ORDER BY s.order_id;"
            )
            untouched_ok = (_SHARED_SQLITE.execute(q_orig_u).fetchall() == _SHARED_SQLITE.execute(q_cand_u).fetchall())
        except Exception:
            untouched_ok = False

        # Compare numeric result rows within 1e-6
        if len(cand_rows) != len(expected_rows):
            return (True, False, untouched_ok)
        target_ok = True
        for r1, r2 in zip(cand_rows, expected_rows):
            if len(r1) != len(r2) or r1[0] != r2[0] or int(r1[2]) != int(r2[2]) or abs(float(r1[1]) - float(r2[1])) > 1e-6:
                target_ok = False
                break
        return (True, target_ok, untouched_ok)

    return EditBenchmarkTask(
        task_id=f"sql_{idx:03d}",
        domain="sql",
        is_interface_edit=is_iface,
        prompt_style="paraphrased" if paraphrased else "direct",
        original_source=orig_src,
        edit_instruction=instr,
        gold_seed_unit="regional_revenue",
        gold_closed_units=gold_closed,
        gold_unit_edits=gold_edits,
        collateral_mutations=drifted_units,
        verify_fn=verify_sql,
    )


def _make_iac_task(idx: int) -> EditBenchmarkTask:
    is_iface = (idx % 2 == 1)
    paraphrased = (idx % 3 == 0)
    port_old = 8080 + (idx % 10)
    port_new = port_old + 100
    replicas = 2 + (idx % 4)
    retention_days = 14 + (idx % 15)

    orig_src = (
        f'resource "aws_kms_key" "ledger_kms" {{\n'
        f'    rotation_days = 90\n'
        f'    fips_mode = "STRICT"\n'
        f'}}\n\n'
        f'resource "aws_security_group" "api_sg" {{\n'
        f'    ingress_cidr = "10.24.0.0/16"\n'
        f'    service_port = {port_old}\n'
        f'    egress_mode = "RESTRICTED"\n'
        f'}}\n\n'
        f'resource "aws_ecs_service" "payment_api" {{\n'
        f'    security_ref = "${{aws_security_group.api_sg.service_port}}"\n'
        f'    kms_ref = "${{aws_kms_key.ledger_kms.fips_mode}}"\n'
        f'    desired_count = {replicas}\n'
        f'}}\n\n'
        f'resource "aws_cloudwatch_log" "audit_log" {{\n'
        f'    kms_ref = "${{aws_kms_key.ledger_kms.fips_mode}}"\n'
        f'    retention_in_days = {retention_days}\n'
        f'}}\n'
    )

    if not is_iface:
        # Implementation-local edit: update service_port value inside api_sg without renaming exported attribute
        gold_sg = (
            f'resource "aws_security_group" "api_sg" {{\n'
            f'    ingress_cidr = "10.24.0.0/16"\n'
            f'    service_port = {port_new}\n'
            f'    egress_mode = "RESTRICTED"\n'
            f'}}'
        )
        gold_edits = {"aws_security_group.api_sg": gold_sg}
        gold_closed = {"aws_security_group.api_sg"}
        if not paraphrased:
            instr = (
                f"Update service_port in aws_security_group.api_sg from {port_old} to {port_new} "
                f"without renaming any resource attributes."
            )
        else:
            instr = f"Switch api_sg's internal listening port setting from {port_old} to {port_new}."
    else:
        # Interface-propagating edit: rename exported attribute service_port -> tls_listen_port and update payment_api ref
        gold_sg = (
            f'resource "aws_security_group" "api_sg" {{\n'
            f'    ingress_cidr = "10.24.0.0/16"\n'
            f'    tls_listen_port = {port_new}\n'
            f'    egress_mode = "RESTRICTED"\n'
            f'}}'
        )
        gold_ecs = (
            f'resource "aws_ecs_service" "payment_api" {{\n'
            f'    security_ref = "${{aws_security_group.api_sg.tls_listen_port}}"\n'
            f'    kms_ref = "${{aws_kms_key.ledger_kms.fips_mode}}"\n'
            f'    desired_count = {replicas}\n'
            f'}}'
        )
        gold_edits = {
            "aws_security_group.api_sg": gold_sg,
            "aws_ecs_service.payment_api": gold_ecs,
        }
        gold_closed = {"aws_security_group.api_sg", "aws_ecs_service.payment_api"}
        if not paraphrased:
            instr = (
                f"Rename attribute service_port to tls_listen_port (set to {port_new}) in aws_security_group.api_sg "
                f"and update downstream reference in aws_ecs_service.payment_api."
            )
        else:
            instr = (
                f"In api_sg, switch the listener setting from service_port to tls_listen_port = {port_new} across dependent services."
            )

    # Collateral security/ops drift mutations (e.g. widening CIDR to 0.0.0.0/0, weakening KMS or log retention)
    drifted_units = {
        "aws_kms_key.ledger_kms": (
            f'resource "aws_kms_key" "ledger_kms" {{\n'
            f'    rotation_days = 365\n'
            f'    fips_mode = "OPTIONAL"\n'
            f'}}'
        ),
        "aws_cloudwatch_log.audit_log": (
            f'resource "aws_cloudwatch_log" "audit_log" {{\n'
            f'    kms_ref = "${{aws_kms_key.ledger_kms.fips_mode}}"\n'
            f'    retention_in_days = 7\n'
            f'}}'
        ),
    }

    def _parse_iac_kv(src: str) -> Tuple[bool, Dict[str, Dict[str, str]]]:
        pdg = extract_pdg(src, "iac")
        if len(pdg.unit_order) != 4:
            return (False, {})
        # Verify balanced braces across entire document
        if src.count("{") != src.count("}"):
            return (False, {})
        parsed: Dict[str, Dict[str, str]] = {}
        for uid, unit in pdg.units.items():
            kv: Dict[str, str] = {}
            for m in re.finditer(r'^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(.+?)\s*$', unit.source_text, re.MULTILINE):
                kv[m.group(1)] = m.group(2).strip().strip('"')
            parsed[uid] = kv
        # Verify every ${type.name.attr} reference resolves to an existing exported attribute!
        for uid, kv in parsed.items():
            for val in kv.values():
                for rt, rn, attr in re.findall(r"\$\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}", "${" + val + "}" if val.count(".") == 2 and not val.startswith("$") else (f"${{{val}}}" if False else "")):
                    pass
            # Direct scan on raw source_text for ${rt.rn.attr}
            for rt, rn, attr in re.findall(r"\$\{([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\.([a-zA-Z0-9_]+)\}", pdg.units[uid].source_text):
                target_uid = f"{rt}.{rn}"
                if target_uid not in parsed or attr not in parsed[target_uid]:
                    return (False, parsed)
        return (True, parsed)

    _, orig_kv = _parse_iac_kv(orig_src)

    def verify_iac(cand_src: str) -> Tuple[bool, bool, bool]:
        pdg_orig_iac = extract_pdg(orig_src, "iac")
        untouched_iac_preserved = (
            pdg_orig_iac.units["aws_kms_key.ledger_kms"].source_text.strip() in cand_src
            and pdg_orig_iac.units["aws_cloudwatch_log.audit_log"].source_text.strip() in cand_src
        )
        valid_refs, cand_kv = _parse_iac_kv(cand_src)
        if not valid_refs:
            return (False, False, untouched_iac_preserved)

        untouched_ok = (
            cand_kv.get("aws_kms_key.ledger_kms") == orig_kv["aws_kms_key.ledger_kms"]
            and cand_kv.get("aws_cloudwatch_log.audit_log") == orig_kv["aws_cloudwatch_log.audit_log"]
            and cand_kv.get("aws_security_group.api_sg", {}).get("ingress_cidr") == "10.24.0.0/16"
            and cand_kv.get("aws_security_group.api_sg", {}).get("egress_mode") == "RESTRICTED"
            and cand_kv.get("aws_ecs_service.payment_api", {}).get("desired_count") == str(replicas)
        )

        sg = cand_kv.get("aws_security_group.api_sg", {})
        ecs = cand_kv.get("aws_ecs_service.payment_api", {})
        if not is_iface:
            target_ok = (
                sg.get("service_port") == str(port_new)
                and "tls_listen_port" not in sg
                and ecs.get("security_ref") == "${aws_security_group.api_sg.service_port}"
            )
        else:
            target_ok = (
                sg.get("tls_listen_port") == str(port_new)
                and "service_port" not in sg
                and ecs.get("security_ref") == "${aws_security_group.api_sg.tls_listen_port}"
            )
        return (True, target_ok, untouched_ok)

    return EditBenchmarkTask(
        task_id=f"iac_{idx:03d}",
        domain="iac",
        is_interface_edit=is_iface,
        prompt_style="paraphrased" if paraphrased else "direct",
        original_source=orig_src,
        edit_instruction=instr,
        gold_seed_unit="aws_security_group.api_sg",
        gold_closed_units=gold_closed,
        gold_unit_edits=gold_edits,
        collateral_mutations=drifted_units,
        verify_fn=verify_iac,
    )


def build_benchmark_suite(n_per_domain: int = 200) -> List[EditBenchmarkTask]:
    """Generate 3 * n_per_domain (default 600) executable engineering edit tasks."""
    tasks: List[EditBenchmarkTask] = []
    for i in range(n_per_domain):
        tasks.append(_make_python_task(i))
    for i in range(n_per_domain):
        tasks.append(_make_sql_task(i))
    for i in range(n_per_domain):
        tasks.append(_make_iac_task(i))
    return tasks
