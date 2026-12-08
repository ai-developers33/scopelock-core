"""Phase 9 & Phase 10: Live 3-Model GPU Runner, 9 Baselines, 8 Live Ablations, Strict PROVED/TESTED/UNKNOWN Accounting & Artifact Retention (Audit Items 8, 10, 12)."""

from __future__ import annotations
import hashlib
import json
import os
import pathlib
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from .adaptive_closure import CounterexampleRecord, run_cegar_adaptive_edit
from .certificates import IndependentCertificateVerifier, build_certificate
from .closure import compute_signature_adaptive_closure
from .constrained_decoder import (
    EditableHole,
    PushdownSplicePlan,
    ScopeLockTokenConstraintProcessor,
    assemble_spliced_artifact,
    compile_splice_plan,
)
from .pdg import ProgramDependenceGraph, extract_pdg
from .public_datasets import EvaluationTask
from .region_optimizer import (
    CostObjective,
    RepairStrategy,
    extract_explicit_protected_sinks,
)
from .semantic_contracts import VerificationOutcome, verify_three_level_preservation


DEFAULT_GPU_MODELS: List[str] = [
    "Qwen/Qwen2.5-Coder-7B-Instruct",
    "deepseek-ai/deepseek-coder-6.7b-instruct",
    "Qwen/Qwen2.5-Coder-3B-Instruct",
]

# Pinned Hugging Face Hub model commit SHAs for deterministic reproducible GPU runs (Audit Item 12)
PINNED_MODEL_REVISIONS: Dict[str, str] = {
    "Qwen/Qwen2.5-Coder-7B-Instruct": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
    "deepseek-ai/deepseek-coder-6.7b-instruct": "e5d64addd26a6a1db0f9b863ef6ee3141936807c",
    "Qwen/Qwen2.5-Coder-3B-Instruct": "09d0bc5b2c2a3a5e78c8b0f0a4d0e6d2c1e9f0b1",
}

NINE_MAIN_METHODS: List[str] = [
    "1_Full_Regen",
    "2_Prompt_Constrained",
    "3_Unified_Diff_Patch",
    "4_Local_AST_Infill",
    "5_Conservative_Dep_Closure",
    "6_Grammar_Constrained_Full",
    "7_CodePlan_Style_Approx",
    "8_SynFix_1Hop_Approx",
    "9_ScopeLock_V2",
]

EIGHT_LIVE_ABLATIONS: List[str] = [
    "Abl1_No_Sig_Closure",
    "Abl2_No_Region_Optimization",
    "Abl3_No_CEGAR_Refinement",
    "Abl4_No_Semantic_Verification",
    "Abl5_No_Token_Level_Masking",
    "Abl6_No_Dep_Conditioned_Constraints",
    "Abl7_No_Header_Probe",
    "Abl8_No_Certificate_Verification",
]


def compute_codebase_sha256(pkg_dir: Optional[str] = None) -> str:
    """Compute deterministic SHA-256 over every `.py` module in `scopelock/` (Audit Item 12)."""
    base = pathlib.Path(pkg_dir) if pkg_dir else pathlib.Path(__file__).resolve().parent
    h = hashlib.sha256()
    for pyf in sorted(base.glob("*.py")):
        h.update(pyf.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(pyf.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def compute_experiment_config_sha256(
    dataset_manifest_sha256: str,
    models: List[str],
    execution_mode: str,
    max_cegar_iterations: int = 3,
    quantization_mode: str = "4bit_nf4_fp16_greedy",
) -> str:
    """Compute immutable experiment configuration digest included in checkpoint filenames & record keys."""
    payload = {
        "schema": "scopelock.exp.v2.1",
        "codebase_sha256": compute_codebase_sha256(),
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "models": models,
        "execution_mode": execution_mode,
        "max_cegar_iterations": max_cegar_iterations,
        "quantization_mode": quantization_mode,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _strip_code_fences(raw: str) -> str:
    txt = raw.strip()
    m = re.search(r"```(?:[a-zA-Z0-9_+-]*)\n(.*?)```", txt, re.DOTALL)
    if m:
        return m.group(1).rstrip() + "\n"
    lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("```")]
    return "\n".join(lines).rstrip() + "\n"


def apply_unified_diff_hunks(original_source: str, diff_text: str) -> Optional[str]:
    """Faithful line-based unified diff (`@@ -l,s +l,s @@`) applier for Method 3 (`3_Unified_Diff_Patch`)."""
    orig_lines = original_source.splitlines()
    hunk_re = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
    lines = diff_text.splitlines()
    hunks: List[Tuple[int, int, List[str]]] = []
    i = 0
    while i < len(lines):
        m = hunk_re.match(lines[i])
        if not m:
            i += 1
            continue
        start_old = int(m.group(1))
        cnt_old = int(m.group(2)) if m.group(2) is not None else 1
        i += 1
        body: List[str] = []
        while i < len(lines) and not hunk_re.match(lines[i]) and not lines[i].startswith(("diff ", "--- ", "+++ ")):
            if lines[i].startswith((" ", "+", "-")):
                body.append(lines[i])
            i += 1
        hunks.append((start_old, cnt_old, body))

    if not hunks:
        return None

    out_lines: List[str] = []
    orig_idx = 0
    for start_old, _cnt_old, body in hunks:
        target_idx = max(0, start_old - 1)
        first_ctx = next((b[1:] for b in body if b.startswith((" ", "-"))), None)
        if first_ctx is not None:
            for delta in (0, -1, 1, -2, 2, -3, 3):
                probe_i = target_idx + delta
                if orig_idx <= probe_i < len(orig_lines) and orig_lines[probe_i].strip() == first_ctx.strip():
                    target_idx = probe_i
                    break
        if target_idx < orig_idx or target_idx > len(orig_lines):
            return None
        out_lines.extend(orig_lines[orig_idx:target_idx])
        cur = target_idx
        for b in body:
            tag, content = b[0], b[1:]
            if tag == " ":
                if cur < len(orig_lines):
                    out_lines.append(orig_lines[cur])
                    cur += 1
            elif tag == "-":
                if cur < len(orig_lines):
                    cur += 1
            elif tag == "+":
                out_lines.append(content)
        orig_idx = cur

    out_lines.extend(orig_lines[orig_idx:])
    return "\n".join(out_lines) + "\n"


class LiveHuggingFaceEngine:
    """4-bit NF4 GPU inference wrapper with genuine `ScopeLockTokenConstraintProcessor` logit masking."""

    def __init__(
        self,
        model: object,
        tokenizer: object,
        model_id: str,
        model_revision: str = "main",
        tokenizer_revision: str = "main",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.model_revision = model_revision
        self.tokenizer_revision = tokenizer_revision

    def format_prompt(self, user_prompt: str) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(self.tokenizer, "chat_template", None):
            msgs = [
                {"role": "system", "content": "You are a precise code editing engine. Output ONLY raw valid code without explanation."},
                {"role": "user", "content": user_prompt},
            ]
            try:
                return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)  # type: ignore[attr-defined]
            except Exception:
                pass
        return user_prompt

    def generate_raw(
        self,
        user_prompt: str,
        max_new_tokens: int = 384,
        logits_processors: Optional[List[object]] = None,
    ) -> Tuple[str, int, int, float]:
        import torch
        from transformers import LogitsProcessorList

        formatted = self.format_prompt(user_prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt").to(self.model.device)  # type: ignore[attr-defined]
        prompt_toks = int(inputs["input_ids"].shape[1])

        lp = LogitsProcessorList(logits_processors) if logits_processors else None
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(  # type: ignore[attr-defined]
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                logits_processor=lp,
                pad_token_id=self.tokenizer.eos_token_id,  # type: ignore[attr-defined]
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = out_ids[0][prompt_toks:]
        gen_toks = int(gen_ids.shape[0])
        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)  # type: ignore[attr-defined]
        return decoded, prompt_toks, gen_toks, dt_ms

    def probe_signature_header(self, pdg: ProgramDependenceGraph, unit_id: str, instruction: str) -> str:
        u = pdg.units[unit_id]
        orig_header = u.source_text.splitlines()[0]
        p = (
            f"Edit instruction: {instruction}\n"
            f"Original declaration:\n{u.source_text}\n"
            f"Write ONLY the updated first declaration header line for `{unit_id}`:\n"
        )
        raw, _, _, _ = self.generate_raw(p, max_new_tokens=24)
        first_ln = _strip_code_fences(raw).strip().splitlines()[0] if raw.strip() else orig_header
        try:
            if pdg.domain == "python" and first_ln.startswith(("def ", "async def ", "class ")):
                stub = first_ln.rstrip(":") + ":\n    pass\n"
                sub_pdg = extract_pdg(stub, "python")
                if unit_id in sub_pdg.units:
                    return sub_pdg.units[unit_id].signature_repr
        except Exception:
            pass
        return u.signature_repr

    def generate_plan_holes(
        self,
        plan: PushdownSplicePlan,
        instruction: str,
        enable_grammar_mask: bool = True,
        enable_dependency_mask: bool = True,
        cex_feedback: Optional[CounterexampleRecord] = None,
    ) -> Tuple[str, int]:
        hole_outputs: Dict[int, str] = {}
        tot_gen = 0
        prefix_acc = ""
        cex_note = (
            f"\nPrevious attempt failed internal check ({cex_feedback.category.value}): {cex_feedback.violated_contract}\n"
            if cex_feedback is not None
            else ""
        )

        for idx, hole in enumerate(plan.holes):
            prefix_acc += plan.frozen_spans[idx].verbatim_text
            next_preview = plan.frozen_spans[idx + 1].verbatim_text[:180]
            constraint_hint = ""
            if hole.required_header_prefix:
                constraint_hint = f"REQUIRED compatible header prefix: `{hole.required_header_prefix}`\n"

            u_prompt = (
                f"### Edit Instruction\n{instruction}{cex_note}\n"
                f"### Preceding Immutable Context\n{prefix_acc[-1000:]}\n\n"
                f"### Target Unit to Edit ({', '.join(hole.unit_ids)})\n"
                f"{constraint_hint}Original unit:\n{hole.original_text}\n"
                f"Following immutable boundary:\n{next_preview}\n\n"
                f"Output ONLY the updated code for {', '.join(hole.unit_ids)}:\n"
            )
            formatted = self.format_prompt(u_prompt)
            p_len = int(self.tokenizer(formatted, return_tensors="pt")["input_ids"].shape[1])  # type: ignore[call-overload]

            processors: List[object] = []
            if enable_grammar_mask or enable_dependency_mask:
                processors.append(
                    ScopeLockTokenConstraintProcessor(
                        tokenizer=self.tokenizer,
                        hole=hole,
                        prompt_input_len=p_len,
                        enable_grammar_mask=enable_grammar_mask,
                        enable_dependency_mask=enable_dependency_mask,
                    )
                )

            max_toks = max(96, min(384, int(len(hole.original_text) // 2) + 96))
            raw, _, g_toks, _ = self.generate_raw(u_prompt, max_new_tokens=max_toks, logits_processors=processors)
            tot_gen += g_toks
            cleaned = _strip_code_fences(raw)
            hole_outputs[idx] = cleaned
            prefix_acc += cleaned

        assembled, _ = assemble_spliced_artifact(plan, hole_outputs, enforce_automaton=enable_grammar_mask)
        return assembled, tot_gen


def execute_single_method_on_task(
    engine: LiveHuggingFaceEngine,
    task: EvaluationTask,
    method_name: str,
    config_sha256: str = "local_unpinned",
    certificate_out_dir: Optional[str] = None,
    artifact_out_dir: Optional[str] = None,
) -> Dict[str, object]:
    """Run one of the 9 main methods or 8 live ablations with zero held-out oracle leakage & full artifact retention."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    orig = task.original_source
    instr = task.edit_instruction
    dom = task.domain
    pdg = extract_pdg(orig, dom)
    explicit_prot = extract_explicit_protected_sinks(instr, pdg)
    verifier = IndependentCertificateVerifier()

    gen_tokens = 0
    cegar_iters = 1
    cert_valid = False
    cert_status = "NO_CERTIFICATE"
    abstained_flag = False
    opt_cost = float(sum(pdg.units[u].token_estimate for u in pdg.unit_order))
    lfp_cost = opt_cost
    authorized_R: Set[str] = set(pdg.unit_order)
    eval_adapter_units: Set[str] = set()
    eval_locked_if: Set[str] = set()

    if method_name == "1_Full_Regen":
        p = f"Apply this edit to the {dom} artifact and output the full updated file:\nInstruction: {instr}\n\nArtifact:\n{orig}"
        raw, _, gen_tokens, _ = engine.generate_raw(p, max_new_tokens=512)
        edited = _strip_code_fences(raw)
        attr = compute_signature_adaptive_closure(instr, pdg)
        authorized_R = attr.closed_region - explicit_prot

    elif method_name == "2_Prompt_Constrained":
        p = (
            f"STRICT INVARIANCE RULE: Modify ONLY the declaration(s) required by the instruction. "
            f"Copy every other function, query CTE, or resource block byte-for-byte verbatim.\n"
            f"Instruction: {instr}\n\nArtifact:\n{orig}"
        )
        raw, _, gen_tokens, _ = engine.generate_raw(p, max_new_tokens=512)
        edited = _strip_code_fences(raw)
        attr = compute_signature_adaptive_closure(instr, pdg)
        authorized_R = attr.closed_region - explicit_prot

    elif method_name == "3_Unified_Diff_Patch":
        numbered = "\n".join(f"{ln}" for ln in orig.splitlines())
        p = (
            f"Emit ONLY a standard unified diff (`@@ -start,count +start,count @@`) applying this edit:\n"
            f"Instruction: {instr}\n\nOriginal file:\n{numbered}\n"
        )
        raw, _, gen_tokens, _ = engine.generate_raw(p, max_new_tokens=256)
        patched = apply_unified_diff_hunks(orig, _strip_code_fences(raw))
        edited = patched if patched is not None else ""
        attr = compute_signature_adaptive_closure(instr, pdg)
        authorized_R = attr.closed_region - explicit_prot

    elif method_name in ("4_Local_AST_Infill", "Abl1_No_Sig_Closure"):
        attr = compute_signature_adaptive_closure(instr, pdg, force_single_node_only=True)
        authorized_R = attr.closed_region - explicit_prot
        if not authorized_R:
            abstained_flag = True
            edited = orig
        else:
            plan = compile_splice_plan(pdg, authorized_R)
            edited, gen_tokens = engine.generate_plan_holes(plan, instr, enable_grammar_mask=True, enable_dependency_mask=False)

    elif method_name == "5_Conservative_Dep_Closure":
        attr = compute_signature_adaptive_closure(instr, pdg, conservative_all_edges=True)
        authorized_R = attr.closed_region - explicit_prot
        plan = compile_splice_plan(pdg, authorized_R)
        edited, gen_tokens = engine.generate_plan_holes(plan, instr, enable_grammar_mask=True, enable_dependency_mask=False)

    elif method_name == "6_Grammar_Constrained_Full":
        full_hole = EditableHole(0, tuple(pdg.unit_order), dom, orig, "")
        p = f"Apply this edit and output the complete {dom} file:\nInstruction: {instr}\n\nArtifact:\n{orig}"
        p_len = int(engine.tokenizer(engine.format_prompt(p), return_tensors="pt")["input_ids"].shape[1])  # type: ignore[call-overload]
        proc = ScopeLockTokenConstraintProcessor(engine.tokenizer, full_hole, p_len, True, False)
        raw, _, gen_tokens, _ = engine.generate_raw(p, max_new_tokens=512, logits_processors=[proc])
        edited = _strip_code_fences(raw)
        attr = compute_signature_adaptive_closure(instr, pdg)
        authorized_R = attr.closed_region - explicit_prot

    elif method_name == "7_CodePlan_Style_Approx":
        attr = compute_signature_adaptive_closure(instr, pdg, transitive_cascade_when_unprobed=True)
        authorized_R = attr.closed_region - explicit_prot
        plan = compile_splice_plan(pdg, authorized_R)
        edited, gen_tokens = engine.generate_plan_holes(plan, instr, enable_grammar_mask=False, enable_dependency_mask=False)

    elif method_name == "8_SynFix_1Hop_Approx":
        attr = compute_signature_adaptive_closure(instr, pdg, force_single_node_only=True)
        seed_u = next(iter(attr.seed_units))
        one_hop = ({seed_u} | pdg.dependents_of(seed_u)) - explicit_prot
        authorized_R = one_hop
        plan = compile_splice_plan(pdg, one_hop)
        edited, gen_tokens = engine.generate_plan_holes(plan, instr, enable_grammar_mask=False, enable_dependency_mask=False)

    else:
        # ScopeLock V2 or one of Ablations 2..8
        use_level_b = method_name != "Abl2_No_Region_Optimization"
        use_cegar = method_name != "Abl3_No_CEGAR_Refinement"
        use_sem_ver = method_name != "Abl4_No_Semantic_Verification"
        use_tok_mask = method_name != "Abl5_No_Token_Level_Masking"
        use_dep_mask = method_name not in ("Abl5_No_Token_Level_Masking", "Abl6_No_Dep_Conditioned_Constraints")
        use_probe = method_name != "Abl7_No_Header_Probe"
        use_cert_ver = method_name != "Abl8_No_Certificate_Verification"

        probe_cb = (lambda uid: engine.probe_signature_header(pdg, uid, instr)) if use_probe else None

        # Audit Item 10: Pass ONLY leak-free `task.pre_delivery_contract_fn` (NEVER `task.heldout_oracle_fn`!)
        res = run_cegar_adaptive_edit(
            orig_source=orig,
            domain=dom,
            prompt_edit=instr,
            candidate_generator=lambda pl, _it, cex: engine.generate_plan_holes(
                pl, instr, enable_grammar_mask=use_tok_mask, enable_dependency_mask=use_dep_mask, cex_feedback=cex
            ),
            task_oracle=task.pre_delivery_contract_fn if use_sem_ver else None,
            sql_db_builder=task.sql_db_builder,
            probe_callback=probe_cb,
            objective=CostObjective.SOURCE_TOKENS,
            allow_level_b_optimization=use_level_b,
            enable_cegar=use_cegar,
            max_total_iterations=3,
        )
        edited = res.edited_source
        gen_tokens = res.total_generated_tokens
        cegar_iters = max(1, res.iterations_used)
        abstained_flag = (res.status == "ABSTAINED")
        authorized_R = res.final_region or res.initial_region or set()
        eval_adapter_units = {u for u, st in res.chosen_strategies.items() if st == RepairStrategy.COMPATIBLE_ADAPTER}
        eval_locked_if = {
            u for u, st in res.chosen_strategies.items()
            if st in (RepairStrategy.PRESERVE_INTERFACE, RepairStrategy.COMPATIBLE_ADAPTER)
        }
        if res.minimality_evidence and res.minimality_evidence.is_feasible:
            opt_cost = res.minimality_evidence.achieved_cost
            lfp_cost = res.minimality_evidence.conservative_lfp_cost

        cert = build_certificate(
            orig_source=orig,
            prompt_edit=instr,
            domain=dom,
            edit_result=res,
            model_id=engine.model_id,
            model_revision=engine.model_revision,
            tokenizer_revision=engine.tokenizer_revision,
        )
        if use_cert_ver:
            verdict = verifier.verify(orig, edited, instr, cert.to_dict(), sql_db_builder=task.sql_db_builder)
            cert_valid = verdict.valid
            cert_status = verdict.recomputed_status
        else:
            # Audit Item 8: Skipping certificate verification MUST NOT mark `certificate_verified = 1`!
            cert_valid = False
            cert_status = "SKIPPED_VERIFICATION"

        if certificate_out_dir:
            os.makedirs(certificate_out_dir, exist_ok=True)
            safe_model = engine.model_id.replace("/", "_")
            cert_file = os.path.join(
                certificate_out_dir,
                f"{config_sha256[:12]}__{safe_model}__{method_name}__{task.task_id}.cert.json",
            )
            with open(cert_file, "w", encoding="utf-8") as cf:
                cf.write(cert.to_json())

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    # Retain every actual generated code artifact on disk (Audit Item 12)
    ext_map = {"python": "py", "sql": "sql", "iac": "tf"}
    edited_sha256 = hashlib.sha256(edited.encode("utf-8")).hexdigest()
    artifact_relpath = ""
    if artifact_out_dir:
        os.makedirs(artifact_out_dir, exist_ok=True)
        safe_model = engine.model_id.replace("/", "_")
        fname = f"{config_sha256[:12]}__{safe_model}__{method_name}__{task.task_id}.{ext_map.get(dom, 'txt')}"
        fpath = os.path.join(artifact_out_dir, fname)
        with open(fpath, "w", encoding="utf-8") as af:
            af.write(edited)
        artifact_relpath = fname

    # Uniform post-hoc evaluation using the SEALED held-out oracle across ALL 9 methods & 8 ablations (Audit Items 8 & 10)
    true_ref_attr = compute_signature_adaptive_closure(instr, pdg, transitive_cascade_when_unprobed=True)
    eval_region = authorized_R if authorized_R else (true_ref_attr.closed_region - explicit_prot)

    vrep = verify_three_level_preservation(
        orig_source=orig,
        edited_source=edited,
        domain=dom,
        authorized_region=eval_region,
        interface_locked_units=eval_locked_if,
        adapter_units=eval_adapter_units,
        explicit_protected_sinks=explicit_prot,
        sql_db_builder=task.sql_db_builder,
    )
    heldout_ok, heldout_msg = (
        task.heldout_oracle_fn(edited)
        if (vrep.syntax_valid and not abstained_flag)
        else (False, "ABSTAINED" if abstained_flag else vrep.syntax_error)
    )

    l1_proved = (vrep.level1_structural_status == VerificationOutcome.PROVED)
    l2_proved = (vrep.level2_interface_status == VerificationOutcome.PROVED)
    sem_val = vrep.level3_semantic_status.value

    # Audit Item 8: Strict certified-success metric requiring ALL FIVE conditions (including PROVED semantic preservation & valid certificate!)
    certified_proved_pass = bool(
        not abstained_flag
        and cert_valid
        and cert_status == "CERTIFIED_PROVED"
        and heldout_ok
        and l1_proved
        and l2_proved
        and vrep.level3_semantic_status == VerificationOutcome.PROVED
    )
    certified_tested_pass = bool(
        not abstained_flag
        and cert_valid
        and cert_status == "CERTIFIED_TESTED"
        and heldout_ok
        and l1_proved
        and l2_proved
        and vrep.level3_semantic_status == VerificationOutcome.TESTED
    )
    certified_unknown_pass = bool(
        not abstained_flag
        and cert_valid
        and cert_status == "CERTIFIED_UNKNOWN"
        and heldout_ok
        and l1_proved
        and l2_proved
        and vrep.level3_semantic_status == VerificationOutcome.UNKNOWN
    )

    # Method-agnostic post-hoc preservation tiers (evaluated identically across baselines & ScopeLock)
    posthoc_proved_pass = bool(not abstained_flag and heldout_ok and l1_proved and l2_proved and sem_val == "PROVED")
    posthoc_tested_pass = bool(not abstained_flag and heldout_ok and l1_proved and l2_proved and sem_val == "TESTED")
    posthoc_unknown_pass = bool(not abstained_flag and heldout_ok and l1_proved and l2_proved and sem_val == "UNKNOWN")
    collateral_drift = bool(
        not abstained_flag
        and (not l1_proved or not l2_proved or vrep.level3_semantic_status == VerificationOutcome.VIOLATED)
    )

    return {
        "config_sha256": config_sha256,
        "task_id": task.task_id,
        "dataset": task.dataset_name,
        "dataset_revision": task.dataset_revision,
        "domain": dom,
        "model_id": engine.model_id,
        "model_revision": engine.model_revision,
        "method": method_name,
        "abstained": int(abstained_flag),
        "syntax_valid": int(vrep.syntax_valid),
        "functional_pass": int(heldout_ok),
        "frozen_span_preserved": int(l1_proved),
        "interface_compatible": int(l2_proved),
        "collateral_drift": int(collateral_drift),
        "certified_proved_pass": int(certified_proved_pass),
        "certified_tested_pass": int(certified_tested_pass),
        "certified_unknown_pass": int(certified_unknown_pass),
        "posthoc_proved_pass": int(posthoc_proved_pass),
        "posthoc_tested_pass": int(posthoc_tested_pass),
        "posthoc_unknown_pass": int(posthoc_unknown_pass),
        "semantic_outcome": sem_val,
        "editable_units_count": len(eval_region),
        "actual_changed_units_count": len(vrep.actual_changed_units),
        "unauthorized_units_count": len(vrep.unauthorized_changed_units),
        "region_opt_cost": round(opt_cost, 2),
        "conservative_lfp_cost": round(lfp_cost, 2),
        "cegar_iterations": cegar_iters,
        "generated_tokens": gen_tokens,
        "latency_ms": round(elapsed_ms, 1),
        "peak_vram_mb": peak_vram_mb,
        "certificate_verified": int(cert_valid),
        "certificate_status": cert_status,
        "edited_artifact_sha256": edited_sha256,
        "artifact_relpath": artifact_relpath,
        "oracle_note": heldout_msg[:140],
    }
