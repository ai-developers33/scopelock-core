"""Stratified terminal-record statistics with explicit pairing and completeness."""

from __future__ import annotations
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import stats


def bootstrap_ci_mean(values: Sequence[float], n_boot: int = 2000, seed: int = 2026) -> Tuple[float, float, float]:
    """Compute sample mean and non-parametric percentile 95% bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot estimate a confidence interval from no observations")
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


def _job_key(row):
    return (str(row.get("config_sha256", "")), str(row["model_id"]), str(row["method"]), str(row["task_id"]))


def _validate_records(records, expected_jobs=None):
    index = {}
    configs = {str(r.get("config_sha256", "")) for r in records}
    if len(configs) > 1:
        raise ValueError("Cannot aggregate mixed experiment configurations")
    revisions = {}
    dataset_revisions = {}
    for row in records:
        key = _job_key(row)
        if key in index:
            raise ValueError(f"Duplicate terminal record: {key}")
        index[key] = row
        revisions.setdefault(str(row["model_id"]), set()).add(str(row.get("model_revision", "")))
        dataset_revisions.setdefault(str(row.get("dataset", "")), set()).add(str(row.get("dataset_revision", "")))
        status = row.get("terminal_status", row.get("status"))
        if status is not None and status not in {"COMPLETED", "ABSTAINED", "TIMEOUT", "ERROR", "INVALID_GENERATION"}:
            raise ValueError(f"Nonterminal or unrecognized status: {status}")
        for field in ("functional_pass", "frozen_span_preserved", "interface_compatible", "collateral_drift", "syntax_valid"):
            if field in row and row[field] not in (0, 1, False, True):
                raise ValueError(f"Nonbinary metric: {field}")
        if status in {"ABSTAINED", "TIMEOUT", "ERROR", "INVALID_GENERATION"} and row.get("functional_pass", 0):
            raise ValueError("Failure/abstention terminal record cannot claim functional success")
    if any(len(v) != 1 for v in revisions.values()) or any(len(v) != 1 for v in dataset_revisions.values()):
        raise ValueError("Mixed revisions in one model or dataset")
    if expected_jobs is not None:
        expected = {_job_key(job): job for job in expected_jobs}
        if len(expected) != len(expected_jobs):
            raise ValueError("Duplicate expected job")
        if set(expected) != set(index):
            raise ValueError(f"Incomplete/mismatched campaign: missing={len(set(expected)-set(index))}, unexpected={len(set(index)-set(expected))}")
        for key, row in index.items():
            if not row.get("terminal_status", row.get("status")):
                raise ValueError("Final analysis requires explicit terminal status")
            if not row.get("config_sha256") or not row.get("model_revision") or not row.get("dataset_revision") or not row.get("group_id"):
                raise ValueError("Final analysis requires config, revisions and group identity")
            for field in ("model_revision", "dataset_revision", "group_id", "dataset", "domain", "split", "input_sha256", "oracle_sha256"):
                if field in expected[key] and row.get(field) != expected[key][field]:
                    raise ValueError(f"Expected job identity mismatch: {field}")
    return index


def _group_bootstrap(values, groups, n_boot=2000, seed=2026):
    """Cluster bootstrap over declared independent task groups within one stratum."""
    arr = np.asarray(values, dtype=float)
    unique_groups = sorted(set(groups))
    mean = float(np.mean(arr))
    if len(unique_groups) < 2:
        return mean, None, None
    clusters = [np.flatnonzero(np.asarray(groups) == group) for group in unique_groups]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(clusters), len(clusters))
        boot.append(float(np.mean(arr[np.concatenate([clusters[i] for i in picked])])))
    low, high = np.percentile(boot, [2.5, 97.5])
    return mean, float(low), float(high)


def summarize_experiment_records(records, reference_method="9_ScopeLock_V2", expected_jobs=None):
    """Stratified, fail-closed terminal-record analysis.

    Final analyses require the exact predeclared job grid. Descriptive analysis
    of a partial checkpoint is explicitly observed-only. No missing job is
    fabricated as success or silently removed from a final denominator.
    Certification is descriptive because ordinary baselines do not issue
    ScopeLock certificates. Paired tests compare functional pass and token cost.
    """
    _validate_records(records, expected_jobs)
    strata = {}
    for row in records:
        stratum = (str(row.get("dataset", "UNKNOWN")), str(row.get("domain", "UNKNOWN")), str(row["model_id"]))
        strata.setdefault(stratum, {}).setdefault(str(row["method"]), {})[str(row["task_id"])] = row
    summary = {}
    pvalues = {}
    for stratum, by_method in sorted(strata.items()):
        reference = by_method.get(reference_method, {})
        for method, task_map in sorted(by_method.items()):
            rows = [task_map[k] for k in sorted(task_map)]
            groups = [str(r.get("group_id", "UNVERIFIED:" + str(r["task_id"]))) for r in rows]
            key = " | ".join((*stratum, method))
            entry = {"dataset": stratum[0], "domain": stratum[1], "model_id": stratum[2], "method": method,
                     "n_runs": len(rows), "n_unique_tasks": len(task_map), "n_groups": len(set(groups)),
                     "denominator_status": "COMPLETE_EXPECTED_GRID" if expected_jobs is not None else "OBSERVED_ONLY_NOT_FINAL",
                     "group_identity_complete": all(r.get("group_id") for r in rows),
                     "ci_method": "percentile cluster bootstrap within dataset/model stratum; n_boot=2000; seed=2026",
                     "certification_comparison": "DESCRIPTIVE_ONLY_NO_CERTIFICATE_BASELINE_TEST"}
            for field, output in [("functional_pass", "functional_pass"), ("certified_proved_pass", "certified_proved_pass"),
                                  ("certified_tested_pass", "certified_tested_pass"), ("certified_unknown_pass", "certified_unknown_pass"),
                                  ("posthoc_proved_pass", "posthoc_proved_pass"), ("posthoc_tested_pass", "posthoc_tested_pass"),
                                  ("posthoc_unknown_pass", "posthoc_unknown_pass"), ("abstained", "abstained"),
                                  ("frozen_span_preserved", "structural_preserved"), ("interface_compatible", "interface_compatible"),
                                  ("syntax_valid", "syntax_valid"), ("collateral_drift", "observed_collateral_drift")]:
                values = [int(r.get(field, 0)) for r in rows]
                mean, low, high = _group_bootstrap(values, groups)
                entry[output + "_pct"] = round(mean * 100, 2)
                entry[output + "_ci95_pct"] = [round(low * 100, 2), round(high * 100, 2)] if low is not None and entry["group_identity_complete"] else [None, None]
            entry["semantic_unknown_pct"] = round(100 * sum(r.get("semantic_outcome", "UNKNOWN") == "UNKNOWN" for r in rows) / len(rows), 2)
            entry["terminal_failures"] = sum(r.get("terminal_status", r.get("status")) in {"ERROR", "TIMEOUT", "INVALID_GENERATION"} for r in rows)
            for field, output in [("generated_tokens", "mean_generated_tokens"), ("latency_ms", "mean_latency_ms")]:
                values = [float(r[field]) for r in rows if r.get(field) is not None and math.isfinite(float(r[field]))]
                if any(v < 0 for v in values):
                    raise ValueError("Negative cost metric")
                entry[output] = round(float(np.mean(values)), 3) if values else None
                entry[field + "_observed_count"] = len(values)
            if method != reference_method and reference:
                entry["missing_pairs_vs_reference"] = len(set(task_map) ^ set(reference))
                entry["n_pairs"] = len(set(task_map) & set(reference))
                if set(task_map) != set(reference):
                    entry["paired_inference_status"] = "BLOCKED_INCOMPLETE_PAIRS"
                else:
                    ids = sorted(task_map)
                    same_groups = all(task_map[i].get("group_id") == reference[i].get("group_id") and task_map[i].get("group_id") for i in ids)
                    independent = same_groups and len({task_map[i]["group_id"] for i in ids}) == len(ids)
                    ref = [int(reference[i].get("functional_pass", 0)) for i in ids]
                    cur = [int(task_map[i].get("functional_pass", 0)) for i in ids]
                    deltas = [a-b for a, b in zip(ref, cur)]
                    pair_groups = [str(task_map[i].get("group_id", "UNVERIFIED:" + i)) for i in ids]
                    mean, low, high = _group_bootstrap(deltas, pair_groups)
                    entry["functional_difference_ref_minus_method_pct"] = round(100*mean, 2)
                    entry["functional_difference_ci95_pct"] = [round(100*low, 2), round(100*high, 2)] if low is not None and same_groups else [None, None]
                    if not independent:
                        entry["paired_inference_status"] = "CLUSTER_CI_ONLY_NO_INDEPENDENT_TASK_TEST"
                    elif expected_jobs is None:
                        entry["paired_inference_status"] = "BLOCKED_FINAL_TESTS_REQUIRE_EXPECTED_GRID"
                    else:
                        p, wins, losses = exact_mcnemar_test(ref, cur)
                        entry["functional_mcnemar_discordant_ref_wins_losses"] = [wins, losses]
                        entry["functional_mcnemar_p_raw"] = p
                        pvalues[key + "::functional_mcnemar"] = p
                        entry["paired_inference_status"] = "PAIRED_UNIQUE_GROUPS_COMPLETE_GRID"
                        if all(task_map[i].get("generated_tokens") is not None and reference[i].get("generated_tokens") is not None for i in ids):
                            p, effect = paired_wilcoxon_and_effect_size([float(reference[i]["generated_tokens"]) for i in ids], [float(task_map[i]["generated_tokens"]) for i in ids])
                            entry["tokens_wilcoxon_p_raw"] = p
                            entry["tokens_rank_biserial_ref_minus_method"] = effect
                            pvalues[key + "::tokens_wilcoxon"] = p
            summary[key] = entry
    for key, adjusted in holm_bonferroni_correction(pvalues).items():
        name, test = key.rsplit("::", 1)
        summary[name][test + "_p_holm"] = adjusted
        summary[name]["multiple_comparison_family"] = "all reported functional McNemar and token Wilcoxon tests in this call"
    return summary
