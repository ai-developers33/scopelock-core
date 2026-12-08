"""Phase 9 & Phase 10: Live 3-Model GPU Runner, 9 Baselines, 8 Live Ablations, Strict PROVED/TESTED/UNKNOWN Accounting & Artifact Retention (Audit Items 8, 10, 12)."""

from __future__ import annotations
import hashlib
import json
import os
import pathlib
import re
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

from .adaptive_closure import CounterexampleRecord, run_cegar_adaptive_edit, validate_expected_policy, policy_digest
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

from .development_protocol import MODELS as PINNED_MODEL_REVISIONS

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
    """Measured generation; token constraints cover JSON and a narrow locked header.

    Python syntax/interfaces are postchecked. Validated SQL/IaC generation is
    unavailable. Call reset_attempt() once per task/method to bind shared budgets.
    """
    def __init__(self, model, tokenizer, model_id, model_revision="main", tokenizer_revision="main",
                 max_total_new_tokens=1024, max_context_tokens=8192, generation_timeout_seconds=180.0):
        self.model, self.tokenizer, self.model_id = model, tokenizer, model_id
        self.model_revision, self.tokenizer_revision = model_revision, tokenizer_revision
        self.max_total_new_tokens = max_total_new_tokens
        self.max_context_tokens = max_context_tokens
        self.generation_timeout_seconds = generation_timeout_seconds
        self.reset_attempt()

    def reset_attempt(self):
        self.calls, self.used_tokens = [], 0
        self.deadline = time.monotonic()+self.generation_timeout_seconds

    def format_prompt(self, user_prompt):
        from .constrained_decoder import UnsupportedDecoding
        if not getattr(self.tokenizer, "chat_template", None):
            raise UnsupportedDecoding("A validated tokenizer chat template is required")
        return self.tokenizer.apply_chat_template([
            {"role": "system", "content": "You are a precise code editing engine. Output only the requested artifact."},
            {"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True)

    def generate_raw(self, user_prompt, max_new_tokens=512, logits_processors=None):
        import base64
        import torch
        from .dev_decode import model_context, _Trace, _sync
        from .constrained_decoder import DecodingRejected
        call = {"status": "started", "user_prompt": user_prompt, "generated_token_ids": None,
                "generated_tokens": None, "mask_applications": 0, "raw_bytes_base64": None}
        self.calls.append(call)
        started, trace, generation_started = time.perf_counter(), None, False
        cap = min(max_new_tokens, self.max_total_new_tokens-self.used_tokens)
        try:
            if cap <= 0:
                raise DecodingRejected("Shared generation-token budget exhausted")
            formatted = self.format_prompt(user_prompt)
            inputs = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
            prompt_ids = [int(x) for x in inputs["input_ids"][0].tolist()]
            call.update(prompt=formatted, prompt_token_ids=prompt_ids, prompt_tokens=len(prompt_ids), max_new_tokens=cap)
            if len(prompt_ids)+cap > self.max_context_tokens:
                raise DecodingRejected("Context budget exceeded without truncation")
            context = model_context(self.model, self.tokenizer)
            trace = _Trace(len(prompt_ids), context.vocab_size, context.stop_ids, self.deadline)
            processors = [trace]+list(logits_processors or [])
            remaining = self.deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Shared generation deadline expired")
            inputs = {k: v.to(self.model.device) for k,v in inputs.items()}
            _sync(self.model); gen_start = time.perf_counter(); generation_started = True
            with torch.inference_mode():
                generated = self.model.generate(**inputs, max_new_tokens=cap, max_time=remaining,
                    do_sample=False, num_beams=1, num_return_sequences=1, min_new_tokens=0,
                    eos_token_id=list(context.stop_ids), pad_token_id=context.stop_ids[0],
                    forced_eos_token_id=None, use_cache=True, logits_processor=processors)
            _sync(self.model); elapsed = time.perf_counter()-gen_start
            ids = [int(x) for x in generated[0,len(prompt_ids):].tolist()]
            self.used_tokens += len(ids)
            call.update(generated_token_ids=ids, generated_tokens=len(ids), generation_seconds=elapsed,
                        raw_model_text=self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))
            content = [t for t in ids if t not in context.stop_ids]
            if any(not 0<=t<context.vocab_size or not context.info.decoded_vocab[t] for t in content):
                raise DecodingRejected("Unsupported non-text or padded token")
            data = b"".join(context.info.decoded_vocab[t] for t in content)
            call.update(raw_bytes_base64=base64.b64encode(data).decode("ascii"), raw_bytes_captured_before_analysis=True)
            trace.finalize(ids)
            text = data.decode("utf-8", errors="strict")
            for processor in logits_processors or []:
                if not hasattr(processor, "finalize"):
                    raise DecodingRejected("Unverifiable external logits processor")
                result = processor.finalize(ids)
                call["mask_validation"] = result
                call["mask_applications"] += processor.mask_applications
                text = result["source"]
            call.update(status="accepted", decoded_source=text)
            return text, len(prompt_ids), len(ids), elapsed*1000
        except Exception as exc:
            call.update(status="rejected", exception_type=type(exc).__name__, error=str(exc))
            if generation_started and call["generated_token_ids"] is None:
                self.used_tokens += cap
                call.update(charged_generation_tokens=cap, observed_partial_token_ids=list(trace.tokens) if trace else [],
                            token_accounting="unknown_total_conservative_full_cap_charge")
            raise
        finally:
            call["callback_applications"] = trace.callbacks if trace else 0
            call["end_to_end_seconds"] = time.perf_counter()-started
            call["mask_telemetry"] = [p.telemetry() for p in logits_processors or [] if hasattr(p, "telemetry")]

    def probe_signature_header(self, pdg, unit_id, instruction):
        u = pdg.units[unit_id]
        prompt = f"Edit instruction: {instruction}\nOriginal declaration:\n{u.source_text}\nWrite only the updated first declaration header for {unit_id}."
        raw, _, _, _ = self.generate_raw(prompt, max_new_tokens=24)
        first = raw.strip().splitlines()[0] if raw.strip() else ""
        if pdg.domain == "python" and first.startswith(("def ", "async def ", "class ")):
            checked = extract_pdg(first.rstrip(":")+":\n    pass\n", "python")
            if unit_id in checked.units:
                return checked.units[unit_id].signature_repr
        from .constrained_decoder import DecodingRejected
        raise DecodingRejected("Signature probe did not produce a validated header")

    def generate_source(self, source, instruction, *, masked=True, max_new_tokens=512, hole=None, check_dependencies=True):
        from .dev_decode import generate_envelope_attempt
        from .constrained_decoder import DecodingRejected, UnsupportedDecoding
        cap = min(max_new_tokens, self.max_total_new_tokens-self.used_tokens)
        if cap <= 0:
            raise DecodingRejected("Shared generation-token budget exhausted")
        remaining = self.deadline-time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Shared generation deadline expired")
        result = generate_envelope_attempt(self.model, self.tokenizer, source, instruction,
            masked=masked, max_input_tokens=self.max_context_tokens-cap, max_new_tokens=cap,
            generation_timeout_seconds=remaining, hole=hole, check_dependencies=check_dependencies)
        self.calls.append(result)
        self.used_tokens += result["generated_tokens"] if result.get("generated_tokens") is not None else result.get("charged_generation_tokens",0)
        if result["status"] != "accepted":
            if result["status"] == "unknown": raise UnsupportedDecoding(result.get("error", "Unsupported generation"))
            if result["status"] == "timeout": raise TimeoutError(result.get("error", "Generation timeout"))
            raise DecodingRejected(result.get("error", "Generated candidate was rejected"))
        return result["source"], result["generated_tokens"]

    def generate_plan_holes(self, plan, instruction, enable_grammar_mask=True,
                            enable_dependency_mask=True, cex_feedback=None):
        from .constrained_decoder import _original_from_plan, UnsupportedDecoding
        if plan.domain != "python":
            raise UnsupportedDecoding("Validated SQL/IaC token decoding is unavailable")
        original = _original_from_plan(plan)
        feedback = (f"\nPrior candidate violated {cex_feedback.category.value}: {cex_feedback.violated_contract}"
                    if cex_feedback is not None else "")
        outputs, generated = {}, 0
        for hole in plan.holes:
            source, count = self.generate_source(original, instruction+feedback,
                masked=enable_grammar_mask, max_new_tokens=512, hole=hole,
                check_dependencies=enable_dependency_mask)
            outputs[hole.hole_index] = source; generated += count
        assembled, validity = assemble_spliced_artifact(plan, outputs, enforce_automaton=True)
        if not all(validity.values()):
            from .constrained_decoder import DecodingRejected
            raise DecodingRejected("A generated hole failed strict assembly")
        return assembled, generated


def execute_single_method_on_task(
    engine: LiveHuggingFaceEngine,
    task: EvaluationTask,
    method_name: str,
    config_sha256: str = "local_unpinned",
    certificate_out_dir: Optional[str] = None,
    artifact_out_dir: Optional[str] = None,
    *,
    expected_policy: Optional[Dict[str, object]] = None,
    pre_delivery_task_contract: Optional[Callable[[str], Tuple[bool, str]]] = None,
) -> Dict[str, object]:
    """Research adapter. A trusted common task policy is required for cross-method scoring."""
    import torch
    if method_name not in NINE_MAIN_METHODS + EIGHT_LIVE_ABLATIONS:
        raise ValueError("Unrecognized experimental method")
    if expected_policy is None:
        raise ValueError("Benchmark scoring requires a task-owned common edit and protection policy")
    if hasattr(engine, "reset_attempt"):
        engine.reset_attempt()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    orig = task.original_source
    instr = task.edit_instruction
    dom = task.domain
    pdg = extract_pdg(orig, dom)
    common = validate_expected_policy(expected_policy, pdg)
    explicit_prot = set(common["protected_units"])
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
        raw, _, gen_tokens, _ = engine.generate_raw(p, max_new_tokens=512)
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
        edited, gen_tokens = engine.generate_source(orig, instr, masked=True, max_new_tokens=512)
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
        use_dep_mask = method_name != "Abl6_No_Dep_Conditioned_Constraints"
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
            task_oracle=pre_delivery_task_contract if use_sem_ver else None,
            expected_policy=common,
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
        abstained_flag = res.status == "ABSTAINED"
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
            expected_policy=common,
        )
        if use_cert_ver:
            verdict = verifier.verify(orig, edited, instr, cert.to_dict(), sql_db_builder=task.sql_db_builder,
                                      expected_policy=common, task_oracle=pre_delivery_task_contract)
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
    eval_region = set(common["allowed_editable_units"])
    eval_locked_if = set(pdg.unit_order) - set(common["interface_mutating_seeds"])
    eval_adapter_units = set()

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

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0
    calls = list(getattr(engine, "calls", []))
    return {
        "status": "ABSTAINED" if abstained_flag else "COMPLETED",
        "split": task.split, "group_id": task.metadata.get("group_id"),
        "common_policy_sha256": policy_digest(common), "tokenizer_revision": engine.tokenizer_revision,
        "generated_token_accounting": "callback receipts" if calls else "legacy calls only",
        "generation_calls": calls, "config_sha256": config_sha256,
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
        "editable_units_count": len(authorized_R),
        "common_editable_units_count": len(eval_region),
        "actual_changed_units_count": len(vrep.actual_changed_units),
        "unauthorized_units_count": len(vrep.unauthorized_changed_units),
        "region_opt_cost": round(opt_cost, 2),
        "conservative_lfp_cost": round(lfp_cost, 2),
        "cegar_iterations": cegar_iters,
        "generated_tokens": sum(c["generated_tokens"] for c in calls) if calls and all(type(c.get("generated_tokens")) is int for c in calls) else (None if calls else gen_tokens),
        "latency_ms": round(elapsed_ms, 1),
        "peak_vram_mb": peak_vram_mb,
        "certificate_verified": int(cert_valid),
        "certificate_status": cert_status,
        "edited_artifact_sha256": edited_sha256,
        "artifact_relpath": artifact_relpath,
        "oracle_note": heldout_msg[:140],
    }
