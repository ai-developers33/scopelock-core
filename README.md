# ScopeLock

Research code for **Certified Minimal-Region Code Editing with Dependency-Aware Constrained Decoding in Large Language Models**, prepared for the journal **Engineering Applications of Artificial Intelligence (EAAI), Elsevier**.

ScopeLock identifies an editable region in a structured artifact, expands it along interface dependencies, and splices edited units between preserved source spans. The benchmark covers Python service modules, SQLite CTE queries, and HCL-like infrastructure configurations.

## What this repository reproduces

| Experiment | Entry point | Protocol | Outputs |
| --- | --- | --- | --- |
| Paper's controlled decoder-channel evaluation | `scopelock/evaluate.py` | 600 generated tasks, 9 configurations, 5 seeds: 27,000 task/configuration/seed evaluations | Five-seed CSV, summary JSON, three PDF figures |
| Supplemental live-model experiment | [GPU notebook](notebooks/scopelock_qwen7b_deepseek7b_colab_t4.ipynb) | 120 tasks, 5 regimes, 2 models: 1,200 task/regime/model evaluations with greedy decoding | Per-model JSONL records, summary JSON, LaTeX table rows |

**The committed results are from the CPU simulation.** Its candidate edits are constructed from gold unit edits and a seeded stochastic error channel while executing the actual dependency analysis, closure, splicing, and domain oracles. The baseline names identify modeled editing strategies; this runner does not execute the original upstream baseline implementations. Its decode-step speedups are estimates, not measured GPU latency. The live notebook downloads and runs model weights separately.

The manuscript and submission documents are distributed separately.

## Repository contents

| Path | Purpose |
| --- | --- |
| `scopelock/pdg.py` | Python, SQL, and IaC dependency extraction |
| `scopelock/closure.py` | Instruction attribution and signature-adaptive closure |
| `scopelock/automaton.py` | Frozen spans, editable holes, and boundary-aware splicing |
| `scopelock/hf_processor.py` | Hugging Face model integration helpers |
| `scopelock/benchmarks.py` | Deterministic task generator and executable verification oracles |
| `scopelock/evaluate.py` | CPU simulation, aggregation, statistical comparisons, and figures |
| `tests/test_scopelock.py` | Five regression tests |
| `results/per_seed_metrics.csv` | 45 method/seed aggregate rows; not individual generated artifacts |
| `results/results_summary.json` | Aggregate means, standard deviations, confidence intervals, and p-values |
| `notebooks/scopelock_qwen7b_deepseek7b_colab_t4.ipynb` | Self-contained supplemental GPU experiment |

## Reproduce the paper's CPU results

### 1. Set up the environment

Use Python 3.12. The verified environment was Linux x86_64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8. The CPU experiment needs no GPU, model download, external dataset, or API key.

```bash
git clone https://github.com/ai-developers33/scopelock-core.git
cd scopelock-core
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5 scipy==1.17.0 matplotlib==3.10.8
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Run the following commands from the repository root. No editable package installation is needed.

### 2. Run the unit tests

```bash
python3 -m unittest discover -s tests -v
```

Expected outcome: **5 tests, OK**. They exercise gold edits, collateral-mutation detection, frozen-unit preservation, signature-driven closure, and spillover handling. These finite regression checks do not establish correctness for arbitrary programs.

### 3. Regenerate the full evaluation

This command writes to `reproduction/`, leaving the committed reference results intact. It also records the code revision and software environment.

```bash
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
import json
import platform
import sqlite3
import subprocess
from scopelock.evaluate import run_full_evaluation

out = Path("reproduction")
seeds = [202601, 202602, 202603, 202604, 202605]
summary = run_full_evaluation(out, seeds=seeds)
environment = {
    "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "sqlite": sqlite3.sqlite_version,
    "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
    "seeds": seeds,
}
(out / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
for method, metrics in summary.items():
    score = metrics["drift_free_pass"]
    print(f"{method:26s} {score['mean']:.2f} +/- {score['ci95']:.2f}%")
print("Outputs:", out.resolve())
PY
```

The generator produces 200 tasks per domain: 100 body-local and 100 interface-coupled edits. Across three domains, this gives 600 tasks, equally divided between the two edit types. Six main methods and three ablations run for each of the five seeds. Preserve the method order and seeds in `evaluate.py`: each random stream is initialized using `seed * 31 + method_index * 997`.

The shorter command `python -m scopelock.evaluate` also runs the full experiment, but writes directly into `results/` and overwrites the reference CSV/JSON. It has no command-line output-directory option; use the Python function above for a separate output directory.

### 4. Verify the regenerated data

```bash
python - <<'PY'
from pathlib import Path
import csv
import json

def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

reference = read_csv(Path("results/per_seed_metrics.csv"))
reproduced = read_csv(Path("reproduction/per_seed_metrics.csv"))
assert len(reproduced) == 45
assert reference == reproduced, "Per-seed metrics differ from the reference"
saved = json.loads(Path("results/results_summary.json").read_text())
rerun = json.loads(Path("reproduction/results_summary.json").read_text())
assert saved == rerun, "Summary differs from the reference"
print("PASS: all 45 CSV rows and all summary values match")
PY
```

On **2026-12-07**, the full evaluation was rerun in the environment listed above: both committed data files were reproduced **byte-for-byte**, and all five unit tests passed. Different numerical-library versions can affect statistical calculations; preserve `environment.json` when investigating a mismatch. PDF metadata and rendering can vary between environments, so PDF byte identity is not the verification criterion.

### Expected controlled-evaluation results

Values below are from `results/results_summary.json`. The interval is the reported five-seed 95% normal-approximation confidence-interval half-width.

| Configuration | Drift-free pass (%) | Collateral drift (%) | Estimated step speedup |
| --- | ---: | ---: | ---: |
| Full-Regen | 67.97 +/- 1.44 | 27.23 +/- 1.18 | 1.00x |
| Prompt-Fence | 78.00 +/- 1.06 | 17.23 +/- 1.46 | 1.00x |
| EfficientEdit-SD | 69.27 +/- 0.87 | 26.13 +/- 0.84 | 4.10x |
| Unified-Diff-Patch | 71.40 +/- 2.13 | 7.23 +/- 0.84 | 2.63x |
| Local-AST-Infill | 49.33 +/- 0.37 | 0.00 +/- 0.00 | 3.95x |
| ScopeLock | 97.07 +/- 0.78 | 0.00 +/- 0.00 | 2.38x |
| ScopeLock-NoSigClosure | 49.37 +/- 0.45 | 0.00 +/- 0.00 | 3.95x |
| ScopeLock-NoPushdownGate | 83.93 +/- 1.14 | 0.00 +/- 0.00 | 2.38x |
| ScopeLock-NoHeaderProbe | 81.90 +/- 0.30 | 0.00 +/- 0.00 | 2.99x |

### Metrics and paper-output mapping

`drift_free_pass` requires all three oracle outcomes: syntax/schema validity, target-edit correctness, and preservation of the checked unaffected behavior. `collateral_drift` is the percentage for which the preservation oracle fails. Python checks execute finite test vectors; SQL checks run against in-memory SQLite fixtures; IaC checks use the supplied HCL-like parser and reference/invariant checks, without deploying Terraform or cloud resources.

The summary reports the mean, sample standard deviation (`ddof=1`), and `ci95 = 1.96 * std / sqrt(5)`. Its Wilcoxon comparison uses 600 paired task scores, each averaged across the five seeds. These task scores are recomputed during evaluation and are not stored individually in the aggregate CSV.

`decode_steps` and `speedup` come from the simulator's step model. Token counts are estimated from character lengths (`len(text) / 3.6`); they are not measured tokenizer counts or wall-clock durations.

| Paper output | Reproduction source |
| --- | --- |
| Main comparison table | Six main-method entries in `results_summary.json`: `drift_free_pass`, `collateral_drift`, `local_pass`, `iface_pass`, `decode_steps`, `speedup` |
| Domain and ablation table | ScopeLock/ablation entries: `python_pass`, `sql_pass`, `iac_pass`, `drift_free_pass`, `syntax_valid`, `wilcoxon_p_vs_scopelock` |
| Architecture figure | `reproduction/fig1_architecture.pdf` |
| Local/interface comparison and drift/pass plot | `reproduction/fig2_domain_pareto.pdf` |
| Domain comparison and ablations | `reproduction/fig3_closure_ablation.pdf` |

## Run the supplemental GPU experiment

[Open the notebook in Google Colab](https://colab.research.google.com/github/ai-developers33/scopelock-core/blob/main/notebooks/scopelock_qwen7b_deepseek7b_colab_t4.ipynb).

1. Select a GPU runtime, preferably a Tesla T4. GPU availability and session limits depend on the Colab account. The supplied NF4 configuration targets CUDA; CPU/MPS operation has not been validated here.
2. Run **Cell 1** to install dependencies and mount Google Drive. Confirm that `torch.cuda.is_available()` is `True` before starting model inference. Drive mounting is optional, but runtime-local outputs may be lost when a session ends.
3. Run **Cell 2** to load the embedded core and construct 120 tasks: 40 per domain, with 60 body-local and 60 interface-coupled edits in total.
4. Run **Cell 3** to define the loaders and decoders, then **Cell 4** to run both models and export results. Models are loaded sequentially.
5. Preserve the JSONL files, summary, software versions, model revisions, and runtime information with the experiment record.

### Actual notebook configuration

| Setting | Value |
| --- | --- |
| Model 1 | `Qwen/Qwen2.5-Coder-7B-Instruct` |
| Model 2 | `deepseek-ai/deepseek-coder-6.7b-instruct` |
| Quantization | 4-bit NF4, double quantization, float16 compute |
| Regimes | Full-Regen, Prompt-Fence, EfficientEdit-SD, Local-AST-Infill, ScopeLock |
| Sampling | Greedy (`do_sample=False`), no five-seed GPU loop |
| Full-artifact generation cap | 320 new tokens |
| Per-hole generation cap | 160 new tokens |
| Header-probe cap | 24 new tokens in the supplied live implementation |
| Prompt lookup | `prompt_lookup_num_tokens=6` for the speculative regime |

The live header-probe cap is **24**, although the manuscript discusses a 16-token probe. The controlled simulator models probe overhead as six decode steps. These are different protocols. The live notebook also omits Unified-Diff-Patch and the three ablations, so it does not reproduce the nine-configuration main table.

The live `EfficientEdit-SD` regime uses Hugging Face prompt lookup rather than an upstream EfficientEdit implementation. Its exception handler retries ordinary generation if the initial generation call fails, without recording a fallback flag. Verify that speculative generation was actually used before interpreting its timing as a speculative-decoding result.

Boundary sanitization/splicing is applied after each generated hole. The notebook does not implement per-token vocabulary masking, explicitly reuse a frozen-span KV cache across hole calls, or record peak GPU memory. Its timing fields describe this supplied harness.

### Output locations and resuming

With Drive mounted, `OUT_ROOT` is:

```text
/content/drive/MyDrive/ScopeLock_EAAI_Q1_Package/live_7b_results
```

The existing folder name is retained for compatibility. If mounting fails or the notebook runs outside Colab, the fallback is `./scopelock_live_7b_results`.

| File | Contents |
| --- | --- |
| `Qwen2.5-Coder-7B-Instruct_records.jsonl` | 600 completed task/regime records for Qwen at the default task count |
| `deepseek-coder-6.7b-instruct_records.jsonl` | 600 completed task/regime records for DeepSeek at the default task count |
| `live_7b_summary.json` | Per-model, per-regime aggregates |
| `live_7b_eaai_table.tex` | Generated supplemental table rows |

Records contain oracle outcomes, generated-token counts, and elapsed seconds; they do not contain the generated artifact text. Rows are appended during execution and explicitly flushed every ten tasks. Re-executing the notebook with the same `OUT_ROOT` skips recorded `(task_id, regime)` pairs for each model. Use a new output directory whenever changing task counts, model revisions, prompts, or decoding settings: the resume key does not include those settings.

After Cell 4, check completeness in a new cell:

```python
for model_id in MODELS:
    path = OUT_ROOT / f"{model_id.split('/')[-1]}_records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    expected = {(task.task_id, regime) for task in ALL_TASKS for regime in REGIMES}
    observed = {(row["task_id"], row["regime"]) for row in rows}
    assert observed == expected and len(rows) == len(expected), path
    print(path.name, len(rows), "complete records")
```

### Live-run provenance and validation status

The notebook currently installs GPU dependencies without version pins and loads model revisions without immutable revision arguments. For a repeat experiment, save `python -m pip freeze`, Python/PyTorch/CUDA versions, the GPU model, both model repository commit SHAs, and the exact notebook/code revision. Reinstall those recorded versions and pass the recorded `revision` to both `AutoTokenizer.from_pretrained` and `AutoModelForCausalLM.from_pretrained` calls. Do not combine records from different configurations in one resume directory.

The CPU experiment was fully rerun. The notebook's Python cells were checked for compilation and its embedded core was exercised locally; **the two-model GPU inference experiment was not executed during this verification**, and no live-model result is claimed by the committed CPU data.

## Keeping reproduction artifacts separate

`README.md` is the documentation exception allowed by `.gitignore`. Other Markdown files, manuscript sources, PDFs, notebook checkpoints, Python caches, the local virtual environment, and the reproduction output directories remain ignored. Generated figure PDFs and supplemental LaTeX rows can be used locally without adding manuscript/submission files to this repository.
