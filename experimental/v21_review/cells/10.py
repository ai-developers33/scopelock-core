# Cell 10: Separate PROVED / TESTED / UNKNOWN / ABSTAINED Statistical Analysis, LaTeX Export & Reproducibility Bundle
import json
import platform
import shutil
import subprocess
import sys
import torch

from scopelock.gpu_baselines_and_runner import EIGHT_LIVE_ABLATIONS, NINE_MAIN_METHODS
from scopelock.stats_analysis import summarize_experiment_records

if not all_records:
    print("No GPU records executed yet (`LAUNCH_GPU_CAMPAIGN = False`). Pre-GPU audit artifacts are ready in:", RESULTS_DIR)
else:
    main_records = [r for r in all_records if r["method"] in NINE_MAIN_METHODS]
    ablation_records = [r for r in all_records if r["method"] in EIGHT_LIVE_ABLATIONS or r["method"] == "9_ScopeLock_V2"]

    overall_main_stats = summarize_experiment_records(main_records, reference_method="9_ScopeLock_V2")
    ablation_stats = summarize_experiment_records(ablation_records, reference_method="9_ScopeLock_V2")

    print("=== STRICT SEPARATE PROVED / TESTED / UNKNOWN / ABSTAINED SUMMARY ===")
    for meth, st in overall_main_stats.items():
        ci = st["certified_proved_ci95_pct"]
        p_holm = st.get("mcnemar_posthoc_proved_p_holm", "REF")
        p_str = f"{p_holm:.2e}" if isinstance(p_holm, float) else str(p_holm)
        print(
            f"{meth:28s} | N={st['n_runs']:4d} | CertPROVED={st['certified_proved_pass_pct']:5.1f}% [{ci[0]:4.1f},{ci[1]:4.1f}] | "
            f"CertTESTED={st['certified_tested_pass_pct']:5.1f}% | CertUNK={st['certified_unknown_pass_pct']:4.1f}% | "
            f"PostHocPROVED={st['posthoc_proved_pass_pct']:5.1f}% | Abstained={st['abstained_pct']:4.1f}% | "
            f"FuncPass={st['functional_pass_pct']:5.1f}% | Drift={st['collateral_drift_pct']:5.1f}% | p_Holm={p_str}"
        )

    pip_freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    env_record = {
        "config_sha256": CONFIG_SHA256,
        "dataset_manifest_sha256": MANIFEST_SHA256,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "pytorch_version": torch.__version__,
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "execution_mode": EXECUTION_MODE,
        "pip_freeze": pip_freeze,
    }
    (RESULTS_DIR / f"environment_lock_{CONFIG_SHA12}.json").write_text(json.dumps(env_record, indent=2), encoding="utf-8")
    (RESULTS_DIR / f"aggregated_stats_summary_{CONFIG_SHA12}.json").write_text(
        json.dumps({"overall_main": overall_main_stats, "ablations": ablation_stats}, indent=2),
        encoding="utf-8",
    )
    shutil.copytree(BASE_PKG_DIR, RESULTS_DIR / "scopelock_v2_1_codebase", dirs_exist_ok=True)
    print("Saved statistical reports, retained artifacts, certificates, and environment lockfile to:", RESULTS_DIR)
