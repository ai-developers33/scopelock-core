# Independently replayed finite-catalog refinement

`run_proof_carrying_edit` supports optional `refinement_catalogs` in the external normative specification. The ordinary zero-refinement path is unchanged. This mode is a narrow executable finite repair model, not an exhaustive search over arbitrary Python, SQL or infrastructure programs.

Each catalog declares exactly `id`, `contract_id`, `exhaustive_assumption`, `candidates` (pairs of `id` and full `artifact`), `obligation` (a mandatory or alternative-repair constraint), and `enumeration_limit`. The contract must be an external target or preservation contract. The declaration is bound by the specification digest. A catalog contains at most 32 artifacts; at most 16 catalogs and 16 source units per permission enumeration are supported. Unknown declarations fail closed.

The controller first independently validates a failed candidate. Its source changes must fit the current exactly optimized region, and the bound contract must produce an actual violation. The controller then parses every catalog artifact, computes actual changed units from source, checks structural correspondence and static interfaces, and reruns the declared contract. An unresolved dependency, unsupported interface or `UNKNOWN` contract blocks promotion. Neither failed generation nor a caller-supplied `valid: true` flag is scope authority.

For every catalog artifact satisfying the predicate, the checker enumerates **all old-model-feasible permission supersets** of its changed units. Mandatory seed permissions are included even if the artifact did not change those units. An obligation is admissible only if every such permission region also satisfies the added constraint, with at least one satisfying artifact having a feasible permission region. This rejects vacuous necessity and any compatible smaller repair that refutes expansion. Only a fresh active obligation can be added, so refinements cannot weaken or replace existing constraints.

After refinement, the optimizer and selected alternative-realization contracts are recomputed. Model-facing feedback contains identifiers, statuses and region metadata only; it excludes catalog sources, failed-candidate evidence, hidden example values and SMT queries. The final candidate must belong to every catalog used to justify a refinement. A different equivalent implementation is outside this mode's finite search assumptions and abstains.

The certificate verifier starts with the original externally supplied region model. It independently replays each failed-candidate check, every catalog assessment, all feasible permission supersets and the monotone model-digest chain. It rejects altered obligations, changed catalogs, missing history, forged predicate results, incorrect model digests and final artifacts outside the used catalogs. Original and final model digests and the catalog exhaustiveness assumptions appear in `verification.refinement`. Historical model invocation and masking telemetry remain unauthenticated; replay establishes the logical derivation, not that a language model historically emitted a particular string.

## Finite-catalog preservation lemma

Let `C` be the current finite permission constraints over unit set `V`, let `A` be an externally frozen finite artifact catalog, and let `P(a)` be its declared observation predicate. Let `Δ(a)` be the independently recomputed changed-unit set. Assume every catalog assessment is complete and sound for the declared predicate; the implementation refuses any `UNKNOWN` assessment. Define

`Q = {(a, R) : a ∈ A, P(a), Δ(a) ⊆ R ⊆ V, R satisfies C}`.

Suppose `Q` is nonempty and exhaustive enumeration establishes that every `(a, R) ∈ Q` also satisfies a proposed obligation `φ`. Then replacing `C` by `C ∧ φ` removes no catalog-realizable feasible permission pair in `Q`.

Proof: every original pair in `Q` satisfies both `C` by definition and `φ` by the exhaustive check, so it satisfies the conjunction. Conversely, any pair satisfying the conjunction satisfies `C`. Therefore the feasible pairs within the declared catalog and predicate are unchanged. Nonemptiness prevents certifying a constraint merely because no repair was established. Repeated application gives the same preservation property for a finite monotone refinement sequence. Final artifact membership in every used catalog ensures the accepted edit stays within the premises used at each step. This establishes no necessity claim about artifacts outside those catalogs.

If `P` is established only by finite executable examples, the relation concerns those declared finite observations. `verification.refinement.status` is `TESTED` and the final edit is never promoted to `CERTIFIED_MODEL_RELATIVE` on that evidence. For supported SMT predicates, soundness remains conditional on the documented bounded pure-language semantics and observation assumptions.

For a catalog of `k` artifacts and `n` units, permission enumeration is at most `k 2^n` feasibility checks, plus independent contract and source analysis. The finite generation/refinement budgets and existing repeated-candidate/cycle checks continue to apply. Every validator and external generator invocation must terminate or have a caller-enforced timeout.

## Executed controls and tests

`python scripts/run_v2_refinement_control.py` runs one fixed-candidate payment example: a changed `price` first alters protected `quote` behavior, the catalog proves a `quote` permission obligation within its two-artifact search space, and the second candidate adjusts `quote` while preserving its outputs. It writes complete source, specification, candidate attempts, certificate and independent replay to `results/v2_controls/refinement.json`. This is a mechanism control, not LLM inference or an independent industrial study.

`tests/test_refinement_replay.py` covers the accepted two-attempt path, changed authority, altered proofs/candidates/model chains, omitted history, final-catalog membership, unknown assessments, refuting smaller repairs, zero budgets, dynamically activated alternative-realization contracts, finite-test status and feedback non-leakage.
