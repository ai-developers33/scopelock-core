# Post-pilot diagnostic review

This follow-up records a separate-agent read-only decoder review after the
reviewed pilot completed. It does not amend the immutable pre-pilot approval,
clear the main-campaign gate, or represent external peer review. The raw archive
has not yet been exported; live counts and timing values are provisional
[observations of executed Colab output](../results/v2_observed/colab_pilot_summary.json).

## Observed outcome

Across three development tasks, Full-Regen achieved two joint successes,
grammar-only localization one, and ScopeLock V2 one. ScopeLock abstained twice.
All nine attempts remain in the denominator. The accepted ScopeLock case uses
finite infrastructure observations and has `VERIFIED_TESTED` status. It is not
a semantic proof. No effectiveness improvement or speedup is established.

## Defects requiring correction before another protocol

| Finding | Frozen source | Consequence |
|---|---|---|
| Grammar-only Python omits default parameters | `scopelock/constrained_decoder.py`, `_python_grammar`, lines 174–177 | It cannot express the requested optional `fee=5` edit. The comment claiming the same syntax fragment is inaccurate. This arm is not a fair Python grammar-only comparison. |
| Unbounded leading SQL whitespace | `_sql_grammar`, lines 215 and 239 | A model can spend its whole token budget on valid padding without beginning the authorized CTE. EOS remains forbidden. |
| Unlimited Python block continuation | `_python_grammar`, lines 197–206 | `statementN+` permits repeated unreachable returns and additional branches. A complete valid function need not be selected as the stopping point. |
| Localized SQL identity is weakened in the baseline | `_sql_grammar`, line 239 | A general identifier can become `WITH`; the subsequent independent unit-identity check rejects the output. |
| Time budget does not cover every phase | `scopelock/experiments/v2_live.py`, `V2HFBackend.generate` | Compilation is not deducted before HF generation; callback delays and completion validation lack a hard external deadline. |

The read-only tokenizer/grammar probes found that the correct optional-fee
function is accepted by ScopeLock with EOS available, while grammar-only rejects
its default-parameter syntax. Adding indentation after the complete return
allows a new Python statement and forbids EOS at that intermediate prefix.
An all-whitespace SQL prefix is likewise legal but incomplete. Active masking
therefore does not guarantee progress toward a complete useful edit. Rejection
of incomplete outputs prevents these failures from being falsely certified.

The SQL grammar-only call recorded 479.101 seconds of call wall time and
99.469 seconds of generation. The residual is not yet attributed. It occurs
inside the generation wrapper, not in the later certificate/oracle stages:
total attempt time was 479.102 seconds. Exact output/token replay and separate
phase instrumentation are needed; attributing it to GPU compilation or a
particular validator would be speculation.

## Required correction and validation sequence

1. Export the complete archive, check its SHA-256, and independently replay the
   nine records and their certificates. Preserve the failed run unchanged.
2. Share supported Python default/annotation syntax across localized methods;
   vary dependency/interface restrictions only. Require the same valid
   optional-fee solution to be expressible by both grammars, and an incompatible
   header to be expressible only by the unconstrained-interface comparator.
3. Preserve the authorized CTE identity in both localized methods and bound
   whitespace. Test whitespace-preferring logits, multi-character tokens and
   Unicode boundaries.
4. Make Python block completion explicit: disallow statements following an
   unconditional return in the same block, while retaining legitimate code
   after conditional branches. Declare statement/expression budgets. Do not
   stop at every accepting prefix, which could truncate a legitimate repair.
5. Measure optimization, compilation, synchronization, generation, token
   decoding, validation, assembly, certification and functional evaluation
   separately. Recompute time remaining after compilation and supervise costly
   stages externally. Preserve partial generations on timeout.
6. Add adversarial regressions, rerun validation, obtain a fresh source-bound
   review, and freeze a distinct corrected pilot. Do not overwrite the earlier
   protocol or select only favorable attempts for later reporting.

Public dataset eligibility, faithful published comparisons, wider semantic
coverage, scalable optimality evidence, three-model experiments, live ablations
and external replication remain unresolved independently of these defects.
