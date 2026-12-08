# ScopeLock

Research artifact for dependency-aware editing of Python, SQL CTEs and HCL-like configurations. Target journal: *Engineering Applications of Artificial Intelligence* (EAAI). This repository is a research prototype, not an accepted-paper claim.

## Evidence and implementation scope

The `experiment-validation` branch separates original simulation results from new oracle controls and real model inference. Frozen spans are copied verbatim and edited units receive **post-generation** boundary checks. The implementation does not provide token-time vocabulary masks, cross-hole KV-cache reuse, general semantic preservation, or a sound dependency analysis for arbitrary programs.

| Evidence | Location | Interpretation |
| --- | --- | --- |
| Original CPU simulation | `results/per_seed_metrics.csv`, `results/results_summary.json` | Gold-derived candidate edits with a stochastic error channel; speedups are modeled decode steps |
| Internal task inventory | `data/legacy/` (regenerated below) | 600 legacy rows reduce to 276 distinct specifications: Python 200, SQL 16, IaC 60; only three structural families, all development data |
| External benchmark | `data/canitedit/` (regenerated below) | 105 CanItEdit programs / 210 instruction views; views share programs and must be grouped statistically |
| Oracle controls | `results/validation/` | Reference, unchanged-input and collateral-mutation controls; not LLM accuracy |
| Real inference | `scopelock/experiments/live.py` | Saves every prompt, raw response, generated artifact, token count, failure, timing, model revision and run manifest |

CanItEdit has 74 programs structurally supported by the current top-level-unit editing scope. The other 31 require module/import changes or added/removed top-level declarations. Reference execution varied between 103/105 and 104/105 across control passes. One case requires `vllm`; timing-based upstream assertions also varied under CPU contention. These test-harness limitations must be resolved or reported separately before a final external benchmark table. This coverage limitation must accompany any restricted-subset result. Whole-program comparators can additionally be reported on a broader set in a separate protocol.

The current SQL controls check empty and edge-case data, including NULLs and duplicate rows, and explicitly verify requested alias changes. IaC checks include HCL parsing and finite custom assertions; they do not establish Terraform provider-schema validity.

## Install and validate

Use Linux and Python 3.12 or later. The isolated evaluator requires bubblewrap and libseccomp; it fails closed if isolation is unavailable.

```bash
git clone --branch experiment-validation https://github.com/ai-developers33/scopelock-core.git
cd scopelock-core
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data,test]'
# Debian/Ubuntu, where permitted:
sudo apt-get install bubblewrap libseccomp2
python3 -m unittest discover -s tests -v
python -m scopelock.experiments.prepare --out data
python -m scopelock.experiments.validate --data data/legacy --out results/validation/legacy_controls.jsonl --workers 2 --timeout 10
python -m scopelock.experiments.validate --data data/canitedit --out results/validation/canitedit_controls.jsonl --workers 2 --timeout 30
```

For all external reference tests, install the evaluator dependencies pinned in `configs/gpu-requirements.lock`. `vllm` is not installed by that lock and its dependent case remains explicitly unsupported. The dataset importer pins the upstream revision, checks the download SHA-256, separates model-facing inputs from reference solutions/tests, and records provenance. CanItEdit's dataset card and current code license differ; the preserved upstream license includes an evaluation-only restriction against model training. Do not use this copy to train models.

## Live GPU pilot

[Open the prepared Colab session](https://colab.research.google.com/drive/1H_2Vbl8X-UDIBDGNtlclEGFcqAVMPzAs).

Use an NVIDIA GPU, install `configs/gpu-requirements.lock`, and save `pip freeze` with the run. Direct dependency pins are provided; the actual run also records its complete installed environment. Qwen2.5-Coder 7B, DeepSeek-Coder 6.7B and Qwen2.5-Coder 3B model/tokenizer revisions are immutable in `configs/live_pilot.json`. NF4 quantization is used on CUDA. No API key is required for these public weights.

```bash
python -m scopelock.experiments.live --model qwen3b --limit 24 --plan-only
python -m scopelock.experiments.live --model qwen3b --limit 24 --out results/live
python -m scopelock.experiments.live --model qwen7b --limit 24 --out results/live
python -m scopelock.experiments.live --model deepseek7b --limit 24 --out results/live
# Replace RUN_DIRECTORY with the exact directory printed by the collector:
python -m scopelock.experiments.analyze RUN_DIRECTORY
```

The 24-case pilot selects four cases from each domain/edit-type stratum, without using model outcomes. Ten methods give 240 task/method records per model. The pilot is development evidence; it is not a held-out generalization result. Greedy decoding uses one accuracy seed. Any latency repetitions need a separate protocol and cannot be counted as independent accuracy samples.

Implemented comparators: full regeneration, prompt fencing, Hugging Face prompt lookup, strict unified-diff patching, local AST-unit infilling, conservative graph closure, ScopeLock, and three ablations. **Prompt-Lookup is not upstream EfficientEdit.** The upstream EfficientEdit draft-model integration is still pending. Every method has the same aggregate output-token ceiling; multi-call methods spend probe tokens from that ceiling. Method order is randomized and logged. No silent fallback or silent prompt truncation is allowed.

The collector verifies exact configuration/data/code/environment identity on resume. The analyzer rejects missing, duplicated or mixed-run records and resamples whole program/family groups. It suppresses confidence intervals for fewer than ten independent groups. Preserve failed attempts in accuracy denominators. Report quality alongside latency; early failures can appear artificially fast.

## Original simulation reproduction

The original CPU data were reproduced byte-for-byte at commit `453112411e04d410437c70b3c1500d4c86d9aa72`. Check out that revision in a separate worktree to reproduce those unchanged archived numbers; this branch contains correctness fixes that may change new evaluations.

```bash
git worktree add ../scopelock-baseline 453112411e04d410437c70b3c1500d4c86d9aa72
cd ../scopelock-baseline
python3 -m unittest discover -s tests -v
python - <<'PYCODE'
from pathlib import Path
from scopelock.evaluate import run_full_evaluation
run_full_evaluation(Path('reproduction'), seeds=[202601,202602,202603,202604,202605])
PYCODE
```

The baseline executes 27,000 simulated task/configuration/seed evaluations. Its aggregate scores must not be combined with live LLM scores or described as measured GPU acceleration.

## Work still needed for journal-level evidence

Complete and audit live inference; add independently grouped, structurally diverse controlled tasks and real project edits; integrate relevant upstream baselines fairly; validate real Terraform configurations; freeze the held-out protocol before model evaluation; measure runtime/memory at matched quality; and perform an independent rerun. A notebook running successfully alone does not justify a 9/10 experimental rating or guarantee journal acceptance.

Manuscript, submission files and paper figures are maintained separately. Only this README is permitted among Markdown files in the code repository.
