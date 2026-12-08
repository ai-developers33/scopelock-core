# ScopeLock V2 independent implementation review

Review date: 7 December 2026 (America/Los_Angeles). Review status: **PASS_FOR_PILOT only; main campaign blocked**. This is an adversarial review by a separate agent in the same development session. It is not an external human peer review, independent laboratory replication, or an EAAI acceptance prediction.

## Decision boundary

The main V2 experiment campaign remains blocked. The exact limited development pilot is approved for source SHA-256 `38a74d15a3bb5937ded5b400e49e26daed5ab0a7723b283e29623c313fd66721` and template SHA-256 `5588f9874b2c7591805ab9ba233806dc325e6d838f25b10c8ad570cf4a6e26e4`. `research/independent_review.json` binds the exact task records, specifications, evaluators, model revision and complete template. Any change requires a matching review; this approval does not authorize the main campaign.

The approved pilot contains exactly three synthetic engineering controls, one pinned Qwen2.5-Coder-3B model, one greedy seed, and three methods: Full-Regen, Grammar-Only-Localized, and ScopeLock-V2. Each task/method has one generation attempt, at most 1,024 new tokens, and an 8,192-token context budget. No catalog scope expansion is exercised. These nine attempts would test integration, not establish generalization, statistical superiority, or a 9/10 research rating.

## What was inspected

The audit examined the typed graph and worklist behavior; Boolean repair model; generator and independent enumeration checker; contract statuses; exact span reconstruction; Python AST-to-SMT semantics; SQLite and HCL observations; normative specification binding; XGrammar integration; GPU result collector; protocol freeze and runtime gate; public-data model/evaluator separation; statistical denominator rules; and published-baseline adapters. The proof statements were checked against their stated implementation boundaries.

The independent audit suite covers systematic enumeration over 128 small permission models, corrupted graph/model/cost/contract/grammar evidence, compiler-invalid Python, unreachable scope declarations, generator semantics, finite catalog permission supersets, structural boundary escapes, real negative-infinity masks, EOS rejection, HCL template escapes, oracle leakage, provenance corruption, and failed-result denominators. These are implementation checks, not sampled LLM experiments.

On the bound source, the independent run completed **175 tests, zero failures/errors, and one explicitly skipped opt-in published-scaffold fixture test**. All three pinned tokenizer replay subcases ran. The exact log is `research/independent_test_output.log`. The parent also completed all 175 tests with zero skips, including the optional published-scaffold fixture (`results/v2_controls/final_tests.log`); that fixture remains fixed-response evidence. Final-source CPU controls accepted 3/3 reference edits and rejected 3/3 unchanged artifacts, rechecked 15 objective/model combinations across three distinct models, and independently replayed one finite-catalog refinement with two supplied candidate attempts. These controls do not contain model inference.

## Corrected findings

| Finding | Consequence before correction | Check required after correction |
|---|---|---|
| Newly discovered dependencies did not receive complete propagation | Deep dependent units could remain protected incorrectly | Complete worklist, long chains, cycles, disconnected components |
| Python AST parsing omitted compiler/scope validation | Unreachable `nonlocal`, `yield`, or local bindings could invalidate a scalar proof | Compile both artifacts; inspect whole function scope; unsupported constructs UNKNOWN |
| Finite repair necessity considered changed sets rather than permission supersets | A valid repair could be falsely ruled out | Quantify every feasible permission superset of actual changed units |
| External domain/objective declarations were not normative | A certificate could certify a different declared problem | Recompute against the external specification |
| Missing terminal newline could consume a frozen declaration as a comment | Protected bytes could survive while structure changed | Boundary-safe strict assembly and final unit identity checks |
| Completion could be counted without any actual mask callback | Post-generation grammar membership could masquerade as constrained generation | Require observed callback/token progression; retain telemetry separately |
| HCL `%{...}` template escaped the reference restriction | An undeclared resource could influence an accepted replacement | Reject unsupported templates in grammar and independent membership checks |
| Pilot approval bound only model names | A different revision or quantization could inherit a reviewed name | Bind the entire unfrozen protocol template digest |
| HCL Boolean/number equality used Python `True == 1` | A changed literal type could be incorrectly accepted | Recursive type-sensitive comparison; precision-losing fractional observations UNKNOWN |
| Generation exceptions reported absent token counts as zero | Failed generations could appear artificially cheap | Unknown final token count is null; observed lower bound and budget charge are separate |

This table records discovered and corrected defects, not a claim that no other bugs exist.

## Remaining blockers for the main campaign

1. **Public evaluation is not complete.** Downloaded or prepared task rows are not executed benchmark results. Official CanItEdit/CodeEditorBench/SWE-bench protocols, applicable test environments, Spider-derived database fixtures, exclusions, and final split controls must be executed and archived. Current extraction coverage is deliberately limited and exclusions can cause strong selection bias.
2. **Published comparison arms are not ready for live claims.** The RepoGraph embedded Agentless scaffold has a fixed-response adapter test. It is a documented local-model adaptation, not a reproduction of published scores or current Agentless. Live execution remains blocked until actual endpoint weight identity, an isolated extraction environment, and scoped review exist. Official SWE-bench Docker evaluation is separate.
3. **V2 live evidence is absent at this review stage.** Historical V1 GPU runs do not validate the new optimizer, contracts, or masks. The proposed 13,500 evaluations, ablations, held-out repositories, and confidence intervals have not been completed.
4. **Adaptive scope claims need narrow interpretation.** Candidate-specific failure does not justify permission expansion. Any accepted catalog refinement must bind an external finite catalog, recompute all relevant cases and permission supersets, retain the completeness assumption, and restrict the final candidate to the declared universe. This does not establish necessity over arbitrary programs.
5. **Optimality certificates do not scale beyond enumeration without a new proof mechanism.** Small models are independently re-enumerated. Larger Z3 results are only FEASIBLE; an unchecked optimizer answer does not establish optimality or an optimality gap. Witness paths can have quadratic total size on chains.
6. **Semantic scope is narrow.** Pure bounded integer/Boolean Python observations may be PROVED relative to the translator and SMT solver. SQL fixture observations and literal HCL checks are TESTED. Mutable state, aliasing, reflection, dynamic dispatch, external services, nondeterminism, provider state, and unsupported language constructs are not covered by a universal preservation guarantee.
7. **Trust and reproduction remain material.** The standalone verifier recomputes evidence, but it shares parsing and contract components with generation; it is not an independently developed verifier. Exact model/software environments, all raw candidates and failure records, source hashes, and result-to-table mappings must be preserved. A clean external installation and full rerun remain necessary.
8. **Novelty remains a hypothesis to substantiate.** Standard reachability, MaxSAT localization, counterexample feedback, semantic token masks, and proof-carrying output are prior art. A defensible claim must center on the exact permission/repair model and independently rechecked composition, with evidence of value beyond those components. No first-of-kind claim or 9/10 rating is supported by this review.

The approved engineering pilot supplies trusted seeds, finite repair alternatives, and contracts explicitly. It does not evaluate automatic instruction-to-contract translation or prove that those supplied models capture every semantic dependency. A digest binds the declarations; it does not establish their completeness or their correspondence to the user's natural-language intent. Report that distinction in any localization or minimality claim.

## Proof audit

The termination and least-closure arguments are standard and valid for finite fixed edge sets. Exact finite optimization follows from exhaustive coverage of all Boolean assignments and a separate predicate/checker. The NP-hardness reduction from vertex cover is appropriate for always-triggered alternatives. Costs must remain nonnegative integers with deterministic tie-breaking.

The decoding theorem assumes the correctness of the established XGrammar engine and tokenizer bridge. A final certificate can recheck language membership; it cannot prove, from an artifact alone, that historical logits were masked. Generation telemetry and live tests establish that operational fact.

The semantic non-interference theorem is a conditional relational simulation statement. Its cross-region assumptions are substantial; byte equality and interface syntax do not discharge them. An implementation must name the observed property, language fragment, input domain, and trusted components for each PROVED instance. Finite tests must retain TESTED status.

## Closest-prior-art challenge

The reviewer independently reopened three primary sources:

- [Counterexample Guided Program Repair Using Zero-Shot Learning and MaxSAT-based Fault Localization](https://pmorvalho.github.io/uploads/papers/aaai25-LLM-CEGIS-Repair.pdf), AAAI 2025, already combines MaxSAT-localized program sketches, training-free LLM completion, and counterexample feedback. ScopeLock must add a different permission-model claim and independently checkable region evidence.
- [Proof-Carrying Code Completions](https://www.cs.ucdavis.edu/~cdstanford/doc/2024/ASEW24b.pdf), ASE Workshops 2024, already proposes independently checked safety proofs for LLM-generated Dafny code. Proof-carrying output alone is not a novelty claim.
- [Monitor-Guided Decoding](https://proceedings.neurips.cc/paper_files/paper/2023/hash/662b1774ba8845fc1fa3d1fc0177ceeb-Abstract-Conference.html), NeurIPS 2023, already uses repository static analysis to constrain generation, including argument-count and stateful protocol examples. Dependency-conditioned masks must be differentiated through their connection to certified edit permissions and declared protected observations.

The broader matrix and source-access qualifications remain in `docs/related_work.md`. Missing reported capabilities are not proof of universal absence.

## Conditions for interpreting a pilot

Retain every failed, invalid, timed-out, and abstained attempt. Separate final delivered success from any rejected candidate's test outcome. Record exact model/tokenizer revisions and quantization, per-call raw token IDs and prompts, mask invocation counts, parser versions, generated artifacts, full certificates, and independent verification reports. Label the three tasks synthetic development controls and their functional checks reused declared contracts. Their repeated checks are not independent held-out evaluation. Report PROVED and TESTED results separately and suppress inferential claims from three program families.

A successful pilot would authorize the next engineering stage only. It would not clear the main blockers above or make the manuscript submission-ready.
