# Independent audit of the revised likelihood-localization pilot

Review status: **PASS_FOR_GENERATION_PILOT**, limited to the exact frozen 24-cell plan below. **The main campaign remains BLOCKED.** This is a separate-agent adversarial audit, not an external peer review. It approves no publication claim or functional experiment.

Approved source SHA-256: `f4eb580463c785fe027c47692f7dea34e844d0cae6a403c9ddb416054c7bfc6d`.

Approved template SHA-256: `6fdbf457b23ce01e89d68f5b49679bdb08a0e5a3f85bac10ee2e74a75e5f503c`.

## Scope and mathematical judgment

The uploaded notebook's complete-program compiler-constrained MAP interpretation is not justified. A unit boundary followed by an ordinary token is not a prefix-free termination event. Even a valid local likelihood bound cannot omit the downstream likelihood factors of a changed prefix. Greedy generation under a different unit prompt also does not solve the stated complete-program objective. Reproducible counterexamples and the untouched notebook's source hashes are retained in the original independent audit directory, `map-notebook-review-d37b95aa/auditor/`; the original notebook SHA-256 is `d37b95aa35f2b069e43024bc2087317086da7b42db18899793bb2954dccc4a57`.

The revised implementation makes the minimum defensible change to its claim: it treats teacher-forced likelihood scores as a **localization heuristic**. The scores are computed along the original prefix and do not establish semantic necessity, minimality, optimal copying, or a MAP edit. The recorded whitespace-extended scoring window is distinct from the authorized AST edit interval. Renamed probability fields describe this window, not an exact-unit or whole-program probability.

A future exact MAP statement would require an explicitly finite candidate universe, a fixed common full-program prompt and tokenization, prefix-free complete candidates with genuine termination, exhaustive scoring of every candidate, fail-closed feasibility checks, and explicit numerical tie/error handling. The defensible conclusion would remain optimality within that finite declared universe. That algorithm is not implemented or approved here.

## Narrow pilot being reviewed

- Six pinned public Python development inputs from six distinct normalized-original groups.
- One pinned Qwen2.5-Coder-3B-Instruct model/tokenizer revision.
- Four neutral in-house methods: full regeneration, preservation prompt, full-source JSON schema, and likelihood-localized JSON patch.
- One greedy generation opportunity and a maximum 1,024 generated tokens per task-method cell; 8,192-token context cap.
- Twenty-four planned workflow cells, including abstentions and failures. No candidate or benchmark code is executed.
- Static syntax/Pyright results and generation telemetry only. Functional correctness and Pass@1 are not measured.

This is an exploratory generation pilot. It is not the broader ScopeLock V2 proof-carrying system, a faithful published-method comparison, or final public-benchmark evaluation.

## Corrected blockers checked in source

The final review inspected the following mechanisms and bound its decision to the source and template digests above.

1. **Claim narrowing.** `scopelock_map/llr_gate.py` explicitly rejects MAP/minimality/semantic-proof interpretations. EOF probability does not authorize append operations. Different generation prompts remain an acknowledged reason the localization score is a heuristic.
2. **Exact structural assembly.** `ast_units.py` uses Python AST byte offsets and exact character conversion. It independently reparses both sides, checks stable declaration correspondence and surrounding AST context, and rejects insertion, renaming, sibling escape, decorator attachment and unauthorized intervals. Protected source gaps are copied exactly. These are source properties, not runtime non-interference.
3. **Actual serialization masking.** `decoding_methods.py` applies the XGrammar logits callback on every emitted step for the two schema methods. Completion requires callback accounting, an explicit EOS, an accepting parser state and independent final payload parsing. It forbids unauthorized patch keys and refuses unconstrained fallback. This is a JSON serialization constraint; Python syntax and behavior are not incrementally proved.
4. **Fail-closed static checking.** `compiler_oracle.py` distinguishes PASS, VIOLATED and UNKNOWN; missing checker/dependency information, malformed checker output and checker failure cannot become success. The source is parsed/compiled for checking, never imported or executed. Static acceptance does not establish instruction compliance or functional correctness.
5. **Finite generation and no automatic expansion.** The reviewed protocol permits one generation call. The editor keeps a fixed selected region, never grants append/neighbor permissions, and retains failed attempts. There is no successful-repair guarantee.
6. **Evidence identity and resume.** The runner binds source, template, review, dataset, task, model and execution identities. It rechecks source around each attempt. Raw original/instruction content, candidate digests and summary counters are checked on resume. A started-but-unfinished cell becomes interrupted rather than gaining another generation opportunity.
7. **No gold leakage through the run path.** Model-facing task rows have an exact allowlisted schema. Reference/test records are stored separately and excluded from the notebook payload. All matching instruction views of selected original programs are reserved for development.

## Remaining limitations, ranked by consequence

**Blocking for a paper-quality or main campaign claim:** There is no functional evaluation, semantic preservation evidence, independently replayed proof certificate, final held-out benchmark protocol, faithful published baseline reproduction, multi-model comparison, or adequately powered statistical analysis in this package. The broader user-requested ScopeLock V2 acceptance criteria therefore remain unmet by this pilot.

**Major methodological limitation:** The likelihood selector is a heuristic conditioned on the original artifact. It may select excessive regions, miss a requested edit, or abstain. Window length and added whitespace can affect scores. There is no calibrated target-attribution guarantee and no scope-minimality claim. Input selection was deliberately compatibility-driven and is not a representative sample.

**Major interpretation limitation:** `accepted` means the method produced an artifact satisfying its own format/assembly and static-analysis checks. A static checker can accept behaviorally wrong code, an unchanged artifact, or a candidate that fails the instruction. Passing finite mechanism tests is not proof of semantic preservation.

**Efficiency limitation:** The pilot uses equal output-token caps, but JSON serialization and localization prefilling impose different prompt and output overheads. Method order is deterministically shuffled, not a balanced large experiment. Cold caches, one model, six groups, quantization, and best-effort between-step generation deadlines preclude inference-speed or generalization claims. Within-call KV caching is used; cross-call KV reuse is not implemented.

**Verification and environment limitation:** Parser/mask tests establish behavior of the tested pinned implementation under the tested tokenizer; callback telemetry is instrumentation, not cryptographic evidence of historical execution. Direct dependency pins plus recorded `pip freeze` are not a complete transitive lock. Dynamic language effects, external services, aliasing and mutable-state behavior are outside this package's semantic evidence.

## Independent executable checks

`review/audit_probes.py` uses inert engine fixtures and safe parsing only. It attacks AST boundary escapes, Unicode/semicolon frozen spans, escaped duplicate JSON keys and invalid Unicode, whitespace-window overreach, source and summary tampering, out-of-directory artifact references, source drift, protocol changes, and accidental reruns. Test controls cannot be aggregated as live-model evidence.

The supplied suite passed **75 tests with zero failures, errors or skips**, including real cached Qwen tokenizer/XGrammar CPU masks. The independent suite passed **16 adversarial probes**. Actual Pyright 1.1.414 controls returned PASS for a known-good function, VIOLATED for an undefined name and UNKNOWN for a missing dependency; a source-side-effect sentinel remained absent. The final post-test source delta was independently reconstructed and verified to be only a notebook explanatory sentence removing an unsupported model-initialization timing claim. The independent probes were rerun against the final source. Full evidence details and hashes are recorded in `review/independent_review.json` and `review/independent_final_checks.json`.

No GPU inference or candidate execution was performed by this reviewer. A successful generation pilot would not remove the main-campaign blockers above.
