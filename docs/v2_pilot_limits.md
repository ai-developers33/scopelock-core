# Reviewed V2 pilot: interpretation and timing limits

The pilot is fixed by `protocols/v2_pilot.json` (SHA-256
`a708e84f5fa510942f48018046a7c84deb0ab241390691bcec215e0df6de9e00`).
Its executable-source digest is
`38a74d15a3bb5937ded5b400e49e26daed5ab0a7723b283e29623c313fd66721`.
It contains three synthetic engineering development cases, one pinned Qwen 3B
model, and three methods, for nine attempts. The full public-data campaign and
live ablations remain blocked by the independent review.

The runtime preflight passed 175 tests with two explicitly optional integration
checks skipped. The separate local validation passed all 175 with no skips.
Neither test run is a count of model evaluations.

## Timeout semantics

The configured 180-second generation limit is **best effort**, not a hard
end-to-end deadline. The frozen collector computes the remaining time before
tokenization and grammar compilation, then supplies that value to Hugging
Face generation. Compilation is therefore not subtracted before that call.
Stopping checks occur between decoding steps and cannot interrupt a blocked
logits callback or first-use CUDA kernel compilation. Contract checks and
independent certificate verification also add end-to-end time.

This limitation was identified while monitoring the frozen pilot. The running
implementation and budgets were not changed. Preserve measured overruns,
invalid terminations and abstentions. Do not describe this protocol as enforcing
a strict 180-second task limit, or infer a speedup from successful cases alone.
Future changes need a new source-bound review and protocol; a process-level
watchdog and explicit compilation/prefill/decoding phases remain work items.

The recorded call fields `tokenize_and_compile_seconds`, `generation_seconds`,
`mask_telemetry`, `output_tokens`, `stopped_at_cap`, `time_budget_expired` and
errors support diagnosis. The first masked call may include cold compilation.
Local CPU grammar timings are not evidence of CUDA compilation cost.

## Evidence boundary

All raw prompts, candidate artifacts, token IDs, failure records, certificates,
verification results, model/software identities and the complete grid must be
exported and checked before manuscript tables are populated. A visible Colab
progress line is an operational observation, not a substitute for the archive.
The draft manuscript currently withholds numerical V2 GPU outcomes.

The three functional evaluation fixtures reuse declared target contracts;
they are not independent held-out test suites. SQL and literal infrastructure
observations use finite tests. Larger permission-model solver results establish
feasibility only. These boundaries apply even when an individual pilot output
is accepted.
