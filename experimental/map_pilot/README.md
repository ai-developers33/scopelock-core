# Reviewed likelihood-localization pilot

This experimental fork repairs the uploaded ScopeLock-MAP notebook. It remains
separate from ScopeLock V2's finite-model optimizer, contracts and independent
certificate verifier. It does not claim globally optimal edits, a MAP
certificate, semantic non-interference, or submission readiness.

The original notebook's six tests pass but miss demonstrated mathematical,
boundary, decoder, compiler and evaluation failures. See `review/` and the
standalone audit report for evidence. The uploaded notebook is unchanged.

## What this pilot actually implements

- A teacher-forced likelihood heuristic over explicitly recorded token windows.
  A window may include adjacent whitespace to complete a tokenizer token; edit
  authorization stays at the original AST interval. It cannot cross another
  unit, the prompt, or non-whitespace trivia. Unsupported alignment abstains.
- Exact Python AST spans, byte-preserving assembly, declaration correspondence
  and protected AST-context checks. These establish structural properties only.
- Actual per-step XGrammar JSON-schema masks with the model's full vocabulary,
  explicit EOS, final grammar replay and strict patch-key checks. Python syntax
  and static interfaces are checked after generation; JSON syntax is not a
  Python grammar or a semantic proof.
- Pyright `PASS`, `VIOLATED` and `UNKNOWN` outcomes. Missing tools, incomplete
  diagnostics, unsupported checker directives and unresolved imports fail closed.
- A finite same-region retry implementation, disabled in this one-call pilot.
  Failed candidates never authorize neighboring units automatically.
- Immutable data/model/protocol identities, retained prompts/token IDs/artifacts,
  terminal failure records, environment-bound resume and a complete-grid check.

## Frozen development plan

Six distinct normalized input groups, one pinned Qwen2.5-Coder-3B-Instruct
revision, four methods: full regeneration, preservation-prompt adaptation,
JSON-schema full-artifact generation, and likelihood-localized schema patches.
These are local experimental methods, not claimed published-method reproductions.

There are 24 planned workflow cells, each with at most one generation and 1,024
output tokens. All use an 8,192-token context cap and the same greedy decoding
settings. Method order is deterministically shuffled per task. The 180-second
generation deadline is best-effort between model steps, not an external watchdog.
Initialization, compiler work and likelihood prefilling have separate costs.

This package contains **no completed GPU results for the new pilot**. The notebook
runs generation and static checking only. It never executes model-generated or
benchmark Python, never mounts Google Drive, and requires no user API key.
Functional correctness and Pass@1 remain `NOT_RUN_REQUIRES_SANDBOX` / null. A
separately reviewed isolated evaluator, official harness controls and evidence
import are required before reporting functional scores.

All six groups and their alternate instruction views are reserved development
data. They cannot be reused as held-out final evaluation after debugging/tuning.
Dataset licenses and source snapshots are recorded in `protocols/public_data_manifest.json`
and `THIRD_PARTY_NOTICES.md`; the project MIT license does not replace them.

## Reproduce preparation and checks

From this directory in a clean Python 3.12/3.13 environment:

```bash
python3 -m pip install -r requirements.lock
python3 scripts/prepare_public_tasks.py --help
python3 -m unittest discover -s tests -v
python3 -m scopelock_map.pilot --validate-only
```

Use the immutable preparation script to download and verify source Parquet
snapshots. It separates generation inputs and oracles. The GPU notebook already
embeds the six prepared inputs and requires the pinned-tokenizer test, so no
benchmark dataset scripts or reference programs execute during setup.

`requirements.lock` pins direct dependencies. Each execution additionally saves
the complete resolved `pip freeze`, hardware/software manifest, model revision,
tokenizer file hashes and source/protocol identities. A different environment
creates a different execution directory. Interrupted cells are recorded, not
silently retried with extra generation opportunities.

## Run the limited pilot

Open `notebooks/ScopeLock_MAP_Reviewed_Pilot_Colab_T4.ipynb` from the repository
root in a new Colab T4 runtime and select Run all. Required tests, review identity,
source/data/protocol hashes, CUDA availability and known-good/known-bad compiler
controls must pass before inference. The full campaign is disabled in code.

To run from a prepared CUDA machine:

```bash
python3 -m scopelock_map.pilot --output generation_results
```

Download the notebook's evidence ZIP before ending the runtime. Inspect
`completion.json`, `records.jsonl`, all `artifacts/`, and `generation_summary.json`.
Workflow/static acceptance is not functional correctness. No final paper table
or significance claim is produced from six development inputs.

## Remaining work

The MAP claim has been withdrawn, not repaired into a global solver. A genuine
finite-candidate MAP study would need full-artifact scoring under one immutable
prompt, a declared candidate set, true termination, feasible-copy handling and
independent optimality checking within that set. This pilot does not implement it.

The larger V2 study still requires reviewed official benchmark evaluation,
functional oracle controls in isolation, three-model experiments, faithful
published baselines, ablations, statistical analysis and export/verification of
raw evidence. SQL and infrastructure localization are outside this Python pilot.
