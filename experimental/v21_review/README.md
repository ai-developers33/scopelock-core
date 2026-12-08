# ScopeLock V2.1 independent review

This directory preserves the code extracted from the December 8, 2026 notebook submission, the revised implementation, and the evidence from their independent review. The earlier V2 and MAP experiments elsewhere in this repository use different implementations and protocols.

The submitted notebook has SHA-256 `310bec3e3dfd72463d3ad764a12eb26f9f22830a1156e14a93393ae96f9f0711`. Its 20 supplied CPU tests pass on the original implementation. The independent probes found false proofs, self-authorized edits, mutable revision fallbacks, and inconsistent experimental comparisons. The original gate’s claims and status labels are retained as historical output in `results/original/`.

The revised library requires an external edit policy and task oracle to certify success. It handles unsupported runtime input domains and effects conservatively. Mandatory seeds survive optimization, including SQL cases where an earlier implementation silently omitted a seed. A feasible incumbent has a different status from a checked optimum. The optimized scalar includes modeling costs. Source byte, token, and unit counts should be reported separately from that scalar.

The development notebook schedules one full-source decoding diagnostic. It compares two arms with the same JSON source envelope, prompt, token cap, and Python compilation check. One arm applies the envelope mask during Hugging Face generation. The optional locked-header constraint for localized editing is outside this experiment. No study result for real pretrained code editors is included here. The full nine-method campaign and general semantic non-interference claims remain open.

## Reproduce the CPU review

Run the commands below from this directory on Linux with Python 3.12, bubblewrap, libseccomp and the system Python at /usr/bin/python3. The review worker executes finite observations in a separate process with read-only system directories, namespace isolation, and a socket-denying kernel filter. The internal Python audit hook adds logging and restrictions. Assertions and the candidate share an interpreter, so finite behavioral results assume cooperative benchmark code.

```bash
python3 -m venv .review-env
. .review-env/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
python -m pip install transformers==4.57.3 huggingface-hub==0.36.2 xgrammar==0.2.9 apache-tvm-ffi==0.1.16
python tooling/fetch_review_data.py
python tooling/run_uploaded_gate.py --source source --cell cells/07.py --output results/original --isolation-module ../../scopelock/experiments/sandbox.py
PYTHONPATH=revised python -m unittest discover -s fixed_tests -v
python probes/pcc_audit.py --source source --out results/pcc_replay.json --label original
python probes/pcc_audit.py --source revised --out results/pcc_replay.json --label revised --assert-expectations
python probes/vc_audit.py --source source --out results/vc_replay_original.json
python probes/vc_audit.py --source revised --out results/vc_replay_revised.json
python probes/final_patch_review.py
```

`source/` contains the 17 submitted Python files. The original cell text needed to reproduce the CPU gate and inspect the old campaign is in `cells/`. The optional command `python tooling/extract_submission.py <original-notebook> --root <empty-directory>` reconstructs the complete extracted source from the matching upload. Running the original suite against the revised implementation has known incompatibilities. Each outcome is recorded in `results/revised/compatibility.json`.

For the independent numerical checks, run `python probes/optimizer_audit.py`, `python probes/optimizer_repair_controls.py`, and `python probes/dependency_repair_regressions.py`. These use small finite graphs, explicit objective coefficients and benign source fixtures. They establish no optimum outside the modeled alternatives.

## Public datasets and oracle calibration

Pinned CanItEdit and HumanEvalPack Python Parquet files hold 105 and 164 source rows, respectively. The static candidate inventory keeps 105 CanItEdit and 80 HumanEvalFix examples. It contains 31 development and 154 potential held-out tasks after grouping by normalized source. Another 40 distinct synthetic inputs span three template families and are development-only. Upstream licenses and dataset identities are recorded per row. CanItEdit has conflicting license metadata between its distribution and code repository. No benchmark payload is redistributed by this review.

```bash
python probes/revised_enrollment.py
python tooling/calibrate_development_oracles.py \
  --canitedit results/provenance_http/datasets_nuprl__CanItEdit_parquet.body \
  --humanevalfix results/provenance_http/datasets_bigcode__humanevalpack_parquet.body \
  --out results/revised/public_dev_calibration.json
```

The six chosen development oracles each passed the upstream corrected program and failed the unchanged input. Choosing small dependency-free examples is a development convenience. The remaining public examples require their own control checks before enrollment. The standalone notebook reads model inputs from a column projection. Reference solutions and test callbacks are absent from the generation manifest. Model weights, corpora and upstream programs remain subject to their own terms.

## Colab development diagnostic

Open [the development notebook](ScopeLock_V2_1_Development_Colab.ipynb) in a fresh Colab session. Preparation runs on CPU. Its manifest assigns six development tasks to three exact model revisions across two families and two decoding arms, giving 36 jobs. On a GPU, set `RUN_DEVELOPMENT_GENERATION = True` to generate candidates. Save the ZIP export to preserve the local checkpoints. The notebook records rejected generations, model-loading errors, timeouts and interrupted attempts. A host restart can lose local files, so it does not provide durable checkpoint storage by itself. Keep the runtime record when comparing cold loading and warmed-up decoding.

The Linux scoring command below requires a complete set of terminal job records. Replace the output path with the extracted archive directory. It rechecks the input manifest against the pinned upstream data and reconstructs accepted source from recorded generation bytes. A valid checksum identifies content and does not authenticate a malicious experiment operator. The recorded runtime and token IDs allow further independent inspection.

```bash
PYTHONPATH=revised python -m scopelock.development_run status --out path/to/export
PYTHONPATH=revised python -m scopelock.development_run score --out path/to/export
```

To reproduce a CPU preparation-only export, run `PYTHONPATH=revised python -m scopelock.development_run prepare --out development-output`. Rebuild the standalone notebook using `python tooling/build_review_notebook.py ScopeLock_V2_1_Development_Colab.ipynb`.

## Results and interpretation

| Evidence | Reproduction record |
| --- | --- |
| Original unit tests, dual-backend checks and scaling timings | `results/original/cell7.log` and `pre_gpu_audit_and_limitations_report.json` |
| Original and revised proof-counterexample outcomes | `results/vc_audit.json`, `results/vc_audit_revised.json`, `results/vc_fix_summary.json` |
| Expected policy, certificate corruption and mutation controls | `results/pcc_audit.json`, runs `original_final` and `revised` |
| Optimizer controls, objective interpretation and unsupported cases | `results/optimizer_audit.json`, `results/optimizer_repair_controls.json`, `results/dependency_optimizer_review.md` |
| Evidence from the real HF callback on a tiny random CPU model and from actual pinned tokenizers | `results/decoder_fixes.json` and `results/revised_tokenizer_replay.json` |
| Public data preparation and finite development-oracle outcomes | `results/revised/enrollment.json` and `results/revised/public_dev_calibration.json` |
| Full regression suite, compatibility and independent final audit | `results/revised/review_summary.json`, `compatibility.json` and `independent_patch_review.json` |
| Actual notebook preparation and observed model attempts | `results/revised/notebook_preparation.json` |

The public candidate inventory has unresolved dependencies, SQL and IaC have limited formal support, and the published-method adapters are approximations. The full benchmark also needs a preregistered common policy, comparable method budgets and faithful published baseline implementations. Six development controls, synthetic scaling and randomly initialized model callbacks cannot establish comparative EAAI results.
