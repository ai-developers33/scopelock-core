# Cell 9: Safety-Latched 3-Model 4-Bit NF4 GPU Campaign (Config-Hashed Checkpoints & Full Artifact Retention)
import gc
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from scopelock.gpu_baselines_and_runner import (
    DEFAULT_GPU_MODELS,
    EIGHT_LIVE_ABLATIONS,
    NINE_MAIN_METHODS,
    PINNED_MODEL_REVISIONS,
    LiveHuggingFaceEngine,
    compute_experiment_config_sha256,
    execute_single_method_on_task,
)

# ======================== AUDIT SAFETY LATCH ========================
# Paused by default per independent audit protocol!
# After verifying Cell 7 (20/20 tests, dual Z3/symbolic audit, and small-instance comparison),
# set `LAUNCH_GPU_CAMPAIGN = True` to run `"PILOT"` or `"FULL_CAMPAIGN"`.
LAUNCH_GPU_CAMPAIGN = False
EXECUTION_MODE = "PILOT"  # Options: "PILOT" | "FULL_CAMPAIGN"
MODELS_TO_EVALUATE = list(DEFAULT_GPU_MODELS)
RUN_ABLATIONS_ON_PRIMARY_MODEL = True
# ====================================================================

CONFIG_SHA256 = compute_experiment_config_sha256(
    dataset_manifest_sha256=MANIFEST_SHA256,
    models=MODELS_TO_EVALUATE,
    execution_mode=EXECUTION_MODE,
)
CONFIG_SHA12 = CONFIG_SHA256[:12]
CHECKPOINT_JSONL = RESULTS_DIR / f"gpu_runs_{EXECUTION_MODE.lower()}_{CONFIG_SHA12}.jsonl"
CERT_RUN_DIR = RESULTS_DIR / "certificates" / CONFIG_SHA12
ARTIFACT_RUN_DIR = RESULTS_DIR / "generated_artifacts" / CONFIG_SHA12

print(f"Experiment Config SHA-256: {CONFIG_SHA256}")
print(f"Config-bound checkpoint file: {CHECKPOINT_JSONL}")

all_records = []
completed_keys = set()
if CHECKPOINT_JSONL.exists():
    for line in CHECKPOINT_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec.get("config_sha256") == CONFIG_SHA256:
                all_records.append(rec)
                completed_keys.add((rec["config_sha256"], rec["model_id"], rec["method"], rec["task_id"]))
    print(f"Loaded {len(completed_keys)} config-matched checkpointed runs.")

def select_stratified_pilot(tasks, per_group: int = 4):
    groups = {}
    for t in tasks:
        groups.setdefault((t.dataset_name, t.domain), []).append(t)
    selected = []
    for key in sorted(groups.keys()):
        selected.extend(groups[key][:per_group])
    return selected

if not LAUNCH_GPU_CAMPAIGN:
    print("GPU campaign is currently PAUSED (`LAUNCH_GPU_CAMPAIGN = False`).")
    print("Inspect `pre_gpu_audit_and_limitations_report.json` from Cell 7, then set `LAUNCH_GPU_CAMPAIGN = True` to launch.")
else:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for live LLM inference. Enable T4 GPU in Runtime -> Change runtime type.")

    ACTIVE_TASKS = select_stratified_pilot(EVAL_TASKS, per_group=4) if EXECUTION_MODE == "PILOT" else EVAL_TASKS
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    for m_idx, model_id in enumerate(MODELS_TO_EVALUATE):
        methods_for_model = list(NINE_MAIN_METHODS)
        if RUN_ABLATIONS_ON_PRIMARY_MODEL and m_idx == 0:
            methods_for_model.extend(EIGHT_LIVE_ABLATIONS)

        pending_pairs = [
            (task, meth)
            for task in ACTIVE_TASKS
            for meth in methods_for_model
            if (CONFIG_SHA256, model_id, meth, task.task_id) not in completed_keys
        ]
        if not pending_pairs:
            print(f"[SKIP] All runs completed for {model_id} under config {CONFIG_SHA12}.")
            continue

        pinned_rev = PINNED_MODEL_REVISIONS.get(model_id)
        print(f"\n=== Loading 4-bit NF4 Model [{m_idx+1}/{len(MODELS_TO_EVALUATE)}]: {model_id} (pinned_rev={pinned_rev}) ===")
        t_load = time.perf_counter()
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=pinned_rev, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=pinned_rev, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
            )
        except Exception as rev_exc:
            print(f"Note: Pinned SHA lookup fallback ({rev_exc}); loading latest and recording exact _commit_hash.")
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
            )

        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model.eval()
        actual_model_rev = str(getattr(model.config, "_commit_hash", pinned_rev or "unknown") or "unknown")
        actual_tok_rev = str(getattr(tokenizer, "init_kwargs", {}).get("_commit_hash", actual_model_rev))
        engine = LiveHuggingFaceEngine(
            model=model,
            tokenizer=tokenizer,
            model_id=model_id,
            model_revision=actual_model_rev,
            tokenizer_revision=actual_tok_rev,
        )
        print(f"Loaded {model_id} (commit={actual_model_rev[:12]}) in {time.perf_counter() - t_load:.1f}s.")

        with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt_f:
            for step_i, (task, meth) in enumerate(pending_pairs, start=1):
                rec = execute_single_method_on_task(
                    engine,
                    task,
                    meth,
                    config_sha256=CONFIG_SHA256,
                    certificate_out_dir=str(CERT_RUN_DIR),
                    artifact_out_dir=str(ARTIFACT_RUN_DIR),
                )
                ckpt_f.write(json.dumps(rec, sort_keys=True) + "\n")
                ckpt_f.flush()
                all_records.append(rec)
                completed_keys.add((CONFIG_SHA256, model_id, meth, task.task_id))
                if step_i % 10 == 0 or step_i == len(pending_pairs):
                    print(
                        f"  [{model_id.split('/')[-1]}] {step_i}/{len(pending_pairs)} | {meth:28s} | "
                        f"CertPROVED={rec['certified_proved_pass']} | CertTESTED={rec['certified_tested_pass']} | "
                        f"CertUNK={rec['certified_unknown_pass']} | Func={rec['functional_pass']} | "
                        f"Drift={rec['collateral_drift']} | {rec['latency_ms']:.0f}ms"
                    )

        del engine, model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
