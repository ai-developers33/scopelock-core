"""Model-facing edit strategies. No reference solution or evaluator is accepted here."""
from __future__ import annotations

import ast
import re
import time
from dataclasses import asdict

from scopelock.automaton import assemble_spliced_artifact, compile_splice_plan
from scopelock.closure import compute_signature_adaptive_closure, score_prompt_to_units
from scopelock.pdg import extract_pdg
from .common import ModelTask

METHODS = ("Full-Regen", "Prompt-Fence", "Prompt-Lookup", "Unified-Diff-Patch",
           "Local-AST-Infill", "Conservative-Closure", "ScopeLock", "ScopeLock-NoSigClosure",
           "ScopeLock-NoBoundaryGate", "ScopeLock-NoHeaderProbe")


def strip_outer_fence(text: str) -> str:
    lines = text.strip().splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
    return "\n".join(lines) + ("\n" if lines else "")


def apply_unified_diff(source: str, patch: str) -> str:
    """Strict in-memory, single-artifact unified patch application; no filesystem writes."""
    lines = patch.splitlines()
    if len(lines) < 3 or not lines[0].startswith("--- ") or not lines[1].startswith("+++ "):
        raise ValueError("Expected single-artifact unified diff headers")
    source_lines = source.splitlines(keepends=True)
    output, cursor, i, hunks = [], 0, 2, 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        match = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
        if not match:
            raise ValueError("Invalid unified diff hunk header")
        old_start, old_n, new_start, new_n = match.groups()
        old_n, new_n = int(old_n or 1), int(new_n or 1)
        start = int(old_start) - (1 if old_n else 0)
        if start < cursor or start > len(source_lines):
            raise ValueError("Overlapping or out-of-range hunk")
        output.extend(source_lines[cursor:start]); cursor = start
        if int(new_start) - (1 if new_n else 0) != len(output):
            raise ValueError("New hunk offset is inconsistent")
        old_seen = new_seen = 0
        i += 1
        last_prefix = None
        while i < len(lines) and not lines[i].startswith("@@ "):
            line = lines[i]
            if line == "\\ No newline at end of file":
                if last_prefix in (" ", "+") and output:
                    output[-1] = output[-1].rstrip("\r\n")
                i += 1
                continue
            if not line or line[0] not in " +-":
                raise ValueError("Invalid hunk line")
            prefix, text = line[0], line[1:]
            if prefix in (" ", "-"):
                if cursor >= len(source_lines) or source_lines[cursor].rstrip("\r\n") != text:
                    raise ValueError("Patch context does not match original source")
                old_seen += 1
                if prefix == " ":
                    output.append(source_lines[cursor]); new_seen += 1
                cursor += 1
            else:
                output.append(text + "\n"); new_seen += 1
            last_prefix = prefix
            i += 1
        if (old_seen, new_seen) != (old_n, new_n):
            raise ValueError("Hunk line counts differ from header")
        hunks += 1
    if not hunks:
        raise ValueError("No hunks in generated patch")
    output.extend(source_lines[cursor:])
    return "".join(output)


def _prompt(task: ModelTask, format_instruction: str) -> str:
    return ("Edit the following artifact to satisfy the instruction. Preserve behavior unrelated to the requested change.\n"
            + "Instruction:\n" + task.instruction + "\n\nOriginal artifact:\n" + task.original_source
            + "\n\nOutput format:\n" + format_instruction)


def _probe_signature(text, unit):
    clean = strip_outer_fence(text).strip()
    if unit.domain != "python":
        # SQL/IaC probes return a complete short unit header/interface notation.
        return clean if clean.startswith(unit.unit_id) and "\n" not in clean else None
    try:
        if clean.startswith("class "):
            tree = ast.parse(clean + ("\n    pass" if clean.endswith(":") else ""))
        else:
            tree = ast.parse(clean + ("\n    pass" if clean.endswith(":") else ""))
        node = tree.body[0]
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return None
        graph = extract_pdg(ast.unparse(node), "python")
        sig = graph.units[node.name].signature_repr
        # A header-only probe cannot observe return-dictionary keys.
        if "->{" in unit.signature_repr and "->{" not in sig:
            sig += unit.signature_repr[unit.signature_repr.index("->{"):]
        return sig
    except (SyntaxError, KeyError, IndexError, ValueError):
        return None


def edit_task(task: ModelTask, method: str, backend, config: dict) -> dict:
    if method not in METHODS:
        raise ValueError("Unknown method: " + method)
    started = time.perf_counter()
    source_tokens = backend.count_tokens(task.original_source)
    full_budget = max(config["min_full_tokens"], int(source_tokens * 1.5) + 128)
    full_budget = min(full_budget, config["max_total_new_tokens"])
    if method in ("Full-Regen", "Prompt-Fence", "Prompt-Lookup", "Unified-Diff-Patch"):
        if method == "Unified-Diff-Patch":
            instruction = "Return ONLY one unified diff, with --- before and +++ after headers and exact context hunks."
        elif method == "Prompt-Fence":
            instruction = "Return ONLY the complete edited artifact. Do not modify any unrelated unit; copy it verbatim."
        else:
            instruction = "Return ONLY the complete edited artifact, without explanations or Markdown fences."
        raw = backend.generate(_prompt(task, instruction), full_budget, "artifact",
                               prompt_lookup=method == "Prompt-Lookup")
        cleaned = strip_outer_fence(raw)
        candidate = apply_unified_diff(task.original_source, cleaned) if method == "Unified-Diff-Patch" else cleaned
        return {"candidate": candidate, "seed_units": [], "selected_units": [], "editable_fraction": 1.0,
                "probe_diagnostics": [], "pipeline_seconds": time.perf_counter() - started,
                "boundary_enforcement": "none", "cross_hole_cache_reuse": False}
    pdg = extract_pdg(task.original_source, task.domain)
    if not pdg.units:
        raise ValueError("No supported editable units")
    scores = score_prompt_to_units(task.instruction, pdg)
    best = max(pdg.unit_order, key=lambda u: scores[u])
    probes, probe_diagnostics = {}, []
    if method == "Local-AST-Infill":
        seeds, region = {best}, {best}
    else:
        attribution = compute_signature_adaptive_closure(task.instruction, pdg)
        seeds = attribution.seed_units
        region = attribution.closed_region
        if method == "ScopeLock-NoSigClosure":
            region = set(seeds)
        if method == "Conservative-Closure":
            region = pdg.reachable_from(seeds)
        elif method != "ScopeLock-NoHeaderProbe":
            visited = set()
            while region - visited:
                for uid in pdg.unit_order:
                    if uid not in region or uid in visited:
                        continue
                    visited.add(uid)
                    unit = pdg.units[uid]
                    form = ("Return ONLY the updated Python def/class header for " + uid + ", ending in a colon."
                            if task.domain == "python" else
                            "Return ONLY the updated interface notation for " + uid + ". Current notation: " + unit.signature_repr)
                    raw = backend.generate(_prompt(task, form), config["probe_tokens"], "probe:" + uid)
                    normalized = _probe_signature(raw, unit)
                    probe_diagnostics.append({"unit": uid, "normalized": normalized,
                                              "valid": normalized is not None})
                    if normalized is not None:
                        probes[uid] = normalized
                attribution = compute_signature_adaptive_closure(task.instruction, pdg, draft_probes=probes)
                if method != "ScopeLock-NoSigClosure":
                    region |= attribution.closed_region
    plan = compile_splice_plan(pdg, region)
    holes = {}
    for i, hole in enumerate(plan.holes):
        uid = hole.unit_ids[0]
        format_instruction = ("Return ONLY the complete updated unit " + uid
                              + ". Do not emit other declarations, explanations or Markdown fences.\n"
                              + "Unit to replace:\n" + hole.original_text)
        cap = min(config["max_hole_tokens"], max(128, int(backend.count_tokens(hole.original_text) * 1.5) + 64))
        holes[i] = strip_outer_fence(backend.generate(_prompt(task, format_instruction), cap, "hole:" + uid))
    enforce = method != "ScopeLock-NoBoundaryGate"
    candidate, validity = assemble_spliced_artifact(plan, holes, enforce_automaton=enforce)
    return {"candidate": candidate, "seed_units": sorted(seeds), "selected_units": sorted(region),
            "editable_fraction": plan.editable_fraction, "hole_validity": validity,
            "probe_diagnostics": probe_diagnostics, "pipeline_seconds": time.perf_counter() - started,
            "boundary_enforcement": "post_generation" if enforce else "none",
            "cross_hole_cache_reuse": False}
