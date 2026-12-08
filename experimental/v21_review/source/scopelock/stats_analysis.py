"""Phase 11: Rigorous Paired Statistical Validation with Separate PROVED / TESTED / UNKNOWN / ABSTAINED Reporting (Audit Item 8)."""

from __future__ import annotations
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import stats


def bootstrap_ci_mean(values: Sequence[float], n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float, float]:
    """Compute sample mean and non-parametric percentile 95% bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if arr.size == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_val, float(lo), float(hi)


def exact_mcnemar_test(binary_a: Sequence[int], binary_b: Sequence[int]) -> Tuple[float, int, int]:
    """Exact two-sided binomial McNemar p-value for paired binary task outcomes."""
    a = np.asarray(binary_a, dtype=int)
    b = np.asarray(binary_b, dtype=int)
    assert a.shape == b.shape, "Paired binary vectors must have identical length"
    n10 = int(np.sum((a == 1) & (b == 0)))
    n01 = int(np.sum((a == 0) & (b == 1)))
    discordant = n10 + n01
    if discordant == 0:
        return 1.0, n10, n01
    pval = float(stats.binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)
    return pval, n10, n01


def paired_wilcoxon_and_effect_size(cont_a: Sequence[float], cont_b: Sequence[float]) -> Tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank p-value and matched-pairs rank-biserial correlation r_rb."""
    a = np.asarray(cont_a, dtype=float)
    b = np.asarray(cont_b, dtype=float)
    diffs = a - b
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if nonzero.size == 0:
        return 1.0, 0.0
    try:
        res = stats.wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        pval = float(res.pvalue)
    except Exception:
        pval = 1.0
    ranks = stats.rankdata(np.abs(nonzero))
    w_pos = float(np.sum(ranks[nonzero > 0]))
    w_neg = float(np.sum(ranks[nonzero < 0]))
    r_rb = (w_pos - w_neg) / max(1e-9, w_pos + w_neg)
    return pval, round(r_rb, 4)


def cohens_h_proportions(p1: float, p2: float) -> float:
    p1_c = min(1.0, max(0.0, p1))
    p2_c = min(1.0, max(0.0, p2))
    return round(2.0 * math.asin(math.sqrt(p1_c)) - 2.0 * math.asin(math.sqrt(p2_c)), 4)


def holm_bonferroni_correction(p_values: Dict[str, float]) -> Dict[str, float]:
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (name, p_raw) in enumerate(ordered):
        mult = m - rank_idx
        p_adj = min(1.0, p_raw * mult)
        running_max = max(running_max, p_adj)
        adjusted[name] = running_max
    return adjusted


def summarize_experiment_records(
    records: List[Dict[str, object]],
    reference_method: str = "9_ScopeLock_V2",
) -> Dict[str, Dict[str, object]]:
    """Aggregate raw per-task JSONL records reporting PROVED, TESTED, UNKNOWN, and ABSTAINED strictly separately."""
    by_method: Dict[str, Dict[Tuple[str, str], Dict[str, object]]] = {}
    for rec in records:
        m = str(rec["method"])
        key = (str(rec["model_id"]), str(rec["task_id"]))
        by_method.setdefault(m, {})[key] = rec

    ref_map = by_method.get(reference_method, {})
    raw_mcnemar_cert_proved_p: Dict[str, float] = {}
    raw_mcnemar_posthoc_proved_p: Dict[str, float] = {}
    raw_token_wilcoxon_p: Dict[str, float] = {}
    summary: Dict[str, Dict[str, object]] = {}

    for m, task_map in sorted(by_method.items()):
        rows = list(task_map.values())
        cert_proved_vec = [int(r.get("certified_proved_pass", 0)) for r in rows]  # type: ignore[arg-type]
        cert_tested_vec = [int(r.get("certified_tested_pass", 0)) for r in rows]  # type: ignore[arg-type]
        cert_unk_vec = [int(r.get("certified_unknown_pass", 0)) for r in rows]    # type: ignore[arg-type]
        ph_proved_vec = [int(r.get("posthoc_proved_pass", 0)) for r in rows]      # type: ignore[arg-type]
        ph_tested_vec = [int(r.get("posthoc_tested_pass", 0)) for r in rows]      # type: ignore[arg-type]
        ph_unk_vec = [int(r.get("posthoc_unknown_pass", 0)) for r in rows]        # type: ignore[arg-type]
        abstain_vec = [int(r.get("abstained", 0)) for r in rows]                  # type: ignore[arg-type]
        func_vec = [int(r["functional_pass"]) for r in rows]                      # type: ignore[arg-type]
        struct_vec = [int(r["frozen_span_preserved"]) for r in rows]              # type: ignore[arg-type]
        iface_vec = [int(r["interface_compatible"]) for r in rows]                # type: ignore[arg-type]
        drift_vec = [int(r["collateral_drift"]) for r in rows]                    # type: ignore[arg-type]
        syn_vec = [int(r["syntax_valid"]) for r in rows]                          # type: ignore[arg-type]
        tok_vec = [float(r["generated_tokens"]) for r in rows]                    # type: ignore[arg-type]
        lat_vec = [float(r["latency_ms"]) for r in rows]                          # type: ignore[arg-type]

        cp_m, cp_lo, cp_hi = bootstrap_ci_mean(cert_proved_vec)
        ct_m, _, _ = bootstrap_ci_mean(cert_tested_vec)
        cu_m, _, _ = bootstrap_ci_mean(cert_unk_vec)
        pp_m, pp_lo, pp_hi = bootstrap_ci_mean(ph_proved_vec)
        pt_m, _, _ = bootstrap_ci_mean(ph_tested_vec)
        pu_m, _, _ = bootstrap_ci_mean(ph_unk_vec)
        ab_m, _, _ = bootstrap_ci_mean(abstain_vec)
        f_m, _, _ = bootstrap_ci_mean(func_vec)
        st_m, _, _ = bootstrap_ci_mean(struct_vec)
        if_m, _, _ = bootstrap_ci_mean(iface_vec)
        d_m, d_lo, d_hi = bootstrap_ci_mean(drift_vec)
        s_m, _, _ = bootstrap_ci_mean(syn_vec)
        t_m, _, _ = bootstrap_ci_mean(tok_vec)
        l_m, _, _ = bootstrap_ci_mean(lat_vec)

        entry: Dict[str, object] = {
            "n_runs": len(rows),
            "certified_proved_pass_pct": round(100.0 * cp_m, 2),
            "certified_proved_ci95_pct": [round(100.0 * cp_lo, 2), round(100.0 * cp_hi, 2)],
            "certified_tested_pass_pct": round(100.0 * ct_m, 2),
            "certified_unknown_pass_pct": round(100.0 * cu_m, 2),
            "posthoc_proved_pass_pct": round(100.0 * pp_m, 2),
            "posthoc_proved_ci95_pct": [round(100.0 * pp_lo, 2), round(100.0 * pp_hi, 2)],
            "posthoc_tested_pass_pct": round(100.0 * pt_m, 2),
            "posthoc_unknown_pass_pct": round(100.0 * pu_m, 2),
            "abstained_pct": round(100.0 * ab_m, 2),
            "functional_pass_pct": round(100.0 * f_m, 2),
            "structural_preserved_pct": round(100.0 * st_m, 2),
            "interface_compatible_pct": round(100.0 * if_m, 2),
            "collateral_drift_pct": round(100.0 * d_m, 2),
            "drift_ci95_pct": [round(100.0 * d_lo, 2), round(100.0 * d_hi, 2)],
            "syntax_valid_pct": round(100.0 * s_m, 2),
            "mean_generated_tokens": round(t_m, 1),
            "mean_latency_ms": round(l_m, 1),
        }

        if m != reference_method and ref_map:
            shared_keys = sorted(set(task_map.keys()) & set(ref_map.keys()))
            if shared_keys:
                ref_cp = [int(ref_map[k].get("certified_proved_pass", 0)) for k in shared_keys]  # type: ignore[arg-type]
                cur_cp = [int(task_map[k].get("certified_proved_pass", 0)) for k in shared_keys]  # type: ignore[arg-type]
                p_mc_cp, n10, n01 = exact_mcnemar_test(ref_cp, cur_cp)
                raw_mcnemar_cert_proved_p[m] = p_mc_cp
                entry["mcnemar_cert_proved_wins_vs_losses"] = [n10, n01]
                entry["cohens_h_cert_proved_vs_ref"] = cohens_h_proportions(float(np.mean(ref_cp)), float(np.mean(cur_cp)))

                ref_pp = [int(ref_map[k].get("posthoc_proved_pass", 0)) for k in shared_keys]  # type: ignore[arg-type]
                cur_pp = [int(task_map[k].get("posthoc_proved_pass", 0)) for k in shared_keys]  # type: ignore[arg-type]
                p_mc_pp, p10, p01 = exact_mcnemar_test(ref_pp, cur_pp)
                raw_mcnemar_posthoc_proved_p[m] = p_mc_pp
                entry["mcnemar_posthoc_proved_wins_vs_losses"] = [p10, p01]

                ref_t = [float(ref_map[k]["generated_tokens"]) for k in shared_keys]  # type: ignore[arg-type]
                cur_t = [float(task_map[k]["generated_tokens"]) for k in shared_keys]  # type: ignore[arg-type]
                p_wx, r_rb = paired_wilcoxon_and_effect_size(ref_t, cur_t)
                raw_token_wilcoxon_p[m] = p_wx
                entry["tokens_rank_biserial_vs_ref"] = r_rb

        summary[m] = entry

    adj_cp = holm_bonferroni_correction(raw_mcnemar_cert_proved_p)
    adj_pp = holm_bonferroni_correction(raw_mcnemar_posthoc_proved_p)
    adj_wx = holm_bonferroni_correction(raw_token_wilcoxon_p)
    for m in raw_mcnemar_cert_proved_p:
        summary[m]["mcnemar_cert_proved_p_raw"] = raw_mcnemar_cert_proved_p[m]
        summary[m]["mcnemar_cert_proved_p_holm"] = adj_cp[m]
    for m in raw_mcnemar_posthoc_proved_p:
        summary[m]["mcnemar_posthoc_proved_p_raw"] = raw_mcnemar_posthoc_proved_p[m]
        summary[m]["mcnemar_posthoc_proved_p_holm"] = adj_pp[m]
    for m in raw_token_wilcoxon_p:
        summary[m]["wilcoxon_tokens_p_raw"] = raw_token_wilcoxon_p[m]
        summary[m]["wilcoxon_tokens_p_holm"] = adj_wx[m]

    return summary
