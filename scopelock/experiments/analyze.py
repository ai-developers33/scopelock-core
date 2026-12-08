"""Regenerate statistics from complete, paired live records; never from simulated scores."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read_jsonl, sha256_file, write_json


def cluster_interval(values, groups, samples=2000, seed=20261207):
    """Task-weighted mean with resampling of whole dependency groups."""
    grouped = defaultdict(list)
    for v, g in zip(values, groups):
        grouped[g].append(float(v))
    point = float(np.mean(values)) if len(values) else None
    if len(grouped) < 10:
        return {"mean": point, "ci95": None, "groups": len(grouped),
                "reason": "fewer_than_10_groups_no_reliable_bootstrap_interval"}
    arrays = [np.asarray(v) for v in grouped.values()]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        indices = rng.integers(0, len(arrays), len(arrays))
        draws.append(float(np.concatenate([arrays[i] for i in indices]).mean()))
    lo, hi = np.quantile(draws, [.025, .975])
    return {"mean": point, "ci95": [float(lo), float(hi)], "groups": len(grouped),
            "bootstrap_samples": samples, "bootstrap_seed": seed}


def summarize(records):
    success = [bool(r.get("oracle", {}).get("joint_success")) for r in records]
    target = [bool(r.get("oracle", {}).get("target_pass")) for r in records]
    groups = [r["group_id"] for r in records]
    times = [r["end_to_end_seconds"] for r in records]
    completed = [r["end_to_end_seconds"] for r in records if r["status"] == "completed"]
    memory = [r.get("peak_allocated_bytes") for r in records if r.get("peak_allocated_bytes") is not None]
    preservation_checked = [r for r in records if r.get("oracle", {}).get("preservation_pass") is not None]
    return {"attempts": len(records), "program_or_family_groups": len(set(groups)),
            "joint_success": cluster_interval(success, groups), "target_pass": cluster_interval(target, groups),
            "valid_count": sum(bool(r.get("oracle", {}).get("valid")) for r in records),
            "preservation_checked": len(preservation_checked),
            "observed_preservation_failures": sum(r["oracle"]["preservation_pass"] is False for r in preservation_checked),
            "statuses": dict(Counter(r["status"] for r in records)),
            "median_e2e_seconds_all_attempts": float(np.median(times)),
            "p95_e2e_seconds_all_attempts": float(np.quantile(times, .95)),
            "median_e2e_seconds_completed": float(np.median(completed)) if completed else None,
            "peak_allocated_bytes_max": max(memory) if memory else None,
            "mean_total_output_tokens": float(np.mean([r.get("output_tokens", 0) for r in records])),
            "fallback_count": sum(any(c.get("fallback_used") for c in r.get("calls", [])) for r in records),
            "capped_generation_count": sum(any(c.get("stopped_at_cap") for c in r.get("calls", [])) for r in records)}


def analyze(run: Path):
    manifest = json.loads((run / "manifest.json").read_text())
    records = read_jsonl(run / "records.jsonl")
    if any(r.get("evidence_kind") != "live_model_inference" for r in records):
        raise ValueError("Simulation, oracle-control or mock records are not live results")
    keys = [(r["task_id"], r["method"], r["seed"]) for r in records]
    conf = manifest["identity"]["config"]
    expected = {(t, m, s) for t in manifest["identity"]["task_ids"] for m in conf["methods"] for s in conf["seeds"]}
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Incomplete/duplicate records; no final table will be emitted")
    if any(r["run_hash"] != manifest["run_hash"] for r in records):
        raise ValueError("Mixed configuration hashes")
    by_method = {m: [r for r in records if r["method"] == m] for m in conf["methods"]}
    summary = {"evidence_kind": "live_model_inference", "run_hash": manifest["run_hash"],
               "records_sha256": sha256_file(run / "records.jsonl"),
               "methods": {m: summarize(rows) for m, rows in by_method.items()},
               "paired_effects_vs_scopelock": {}, "strata": {}}
    if "ScopeLock" in by_method:
        scope = {(r["task_id"], r["seed"]): r for r in by_method["ScopeLock"]}
        for method, rows in by_method.items():
            if method == "ScopeLock":
                continue
            differences, groups = [], []
            for r in rows:
                other = scope[(r["task_id"], r["seed"])]
                differences.append(int(bool(other["oracle"].get("joint_success"))) - int(bool(r["oracle"].get("joint_success"))))
                groups.append(r["group_id"])
            summary["paired_effects_vs_scopelock"][method] = cluster_interval(differences, groups)
    for field in ("domain", "style"):
        summary["strata"][field] = {}
        for value in sorted({str(r.get(field)) for r in records}):
            summary["strata"][field][value] = {m: summarize(part) for m, rows in by_method.items()
                                               if (part := [r for r in rows if str(r.get(field)) == value])}
    summary["interpretation"] = [
        "All attempted runs remain in accuracy denominators, including failures.",
        "Intervals resample whole repository/program/template groups; seed/style views stay together.",
        "Method differences are exploratory unless the frozen protocol identifies a primary contrast.",
        "All-attempt latency includes early failures; compare quality and completed-task latency before claiming speedup.",
        "Zero observed failures is not a semantic guarantee."
    ]
    write_json(run / "analysis.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    print(json.dumps(analyze(a.run), indent=2))


if __name__ == "__main__":
    main()
