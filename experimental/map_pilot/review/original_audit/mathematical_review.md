# Independent mathematical audit: ScopeLock-MAP notebook

Audited notebook SHA-256: `d37b95aa35f2b069e43024bc2087317086da7b42db18899793bb2954dccc4a57`.

**Decision: the stated global compiler-constrained MAP and unrestricted local copy-certificate claims are not justified.** The first-divergence calculation has a valid, narrower interpretation for prefix-free terminated alternatives under a fixed conditioning prefix. The supplied implementation does not enforce those premises, and that local result does not establish whole-program MAP optimality.

This audit inspected the safely extracted source, ran two reviewed CPU-only supplied mathematical tests, and executed nine explicit finite mathematical/partition checks. No model weights, downloads, browser, notebook setup cells, or GPU inference were used. All seven supplied source files still match their extraction hashes (`source_integrity.json`). The probability examples below are counterexamples to mathematical claims, not experimental model results.

## Severity-ranked findings

### P0 — The unrestricted first-divergence partition is false with an ordinary lookahead token

**References:** `cell_00.md:17–19`; `source/scopelock_map/llr_gate.py:9–21`, `:87–96`, `:241–247`; supplied test `source/tests/test_scopelock_map.py:51`, `:88–103`.

The argument assumes every competing terminated string first diverges from the copied string at some index up to `M`. That requires a prefix-free terminal representation. An ordinary next source token does not provide it: a shorter alternative plus that token can be a proper prefix of the copy plus that token.

Concrete counterexample: choose unit `u = a`, ordinary boundary `a`, and `P(a | a^k) = 0.9`, `P(b | a^k) = 0.1`. The copied sequence is `aa`, probability `0.81`. The allowed alternative `u' = empty` followed by boundary `a` has probability `0.9`. It has no first divergent token in the proposed partition. The implemented envelope is `-2.091864`, whereas the actual alternative log ratio is `log(0.9/0.81) = 0.105361`. With `lambda = 0.05`, the function returns `certified_map_copy = true`, yet the alternative's penalized objective is higher by `0.055361`.

The supplied random-tree test avoids this case by excluding its delimiter from all content tokens, making its candidates prefix-free. Passing that test therefore does not validate the implementation's ordinary lookahead boundary. It also enumerates only lengths zero through five, not every finite sequence.

### P0 — Even a valid local copy bound does not certify global MAP under the stated objective

**References:** `cell_00.md:12–19`; `source/scopelock_map/llr_gate.py:4–6`, `:19–21`; `source/scopelock_map/decoding_methods.py:350–420`.

A complete-program probability includes the entire later suffix, whose conditional probability changes when an earlier unit changes. Comparing only `unit + one lookahead token` omits this factor. The missing suffix can reverse the ranking even if every candidate compiles and the local alternatives satisfy the prefix-free premise.

The reproducible finite example uses first-unit choices `a`/`b`, common next token `Y`, and ten possible number suffixes. Let `P(a)=0.6`, `P(b)=0.4`, `P(Y|a)=P(Y|b)=0.99`; following `aY`, each number has probability `0.1`; following `bY`, number zero has probability `0.99`. EOS has probability `0.99`. All complete candidates represent valid two-assignment Python programs.

At `lambda=0.1`, the first-unit local envelope is `-0.395415`, so copying `a` is certified. Nevertheless:

| Complete candidate | Probability | Changed units | Penalized log score |
|---|---:|---:|---:|
| `x=0; y=0` (best candidate with first unit copied) | 0.058806 | 0 | -2.833511 |
| `x=1; y=0` | 0.3881196 | 1 | -1.046442 |

The frozen unit excludes the true best candidate of this finite feasible set by `1.787070` objective units. A later prefill pass does not establish that previously excluded upstream alternatives were unnecessary.

The posterior formulation itself can be defined coherently once its tokenization, candidate universe, edit correspondence, and validity oracle are fixed. The implementation does not optimize that posterior. A finite edit penalty also expresses a likelihood/edit tradeoff; it is not a lexicographic minimum-edit guarantee.

### P1 — The executed generation and relaxation policy is heuristic, not a MAP optimization algorithm

**References:** `source/scopelock_map/decoding_methods.py:170–204`, `:210–235`, `:353–375`, `:397–459`; `source/scopelock_map/llr_gate.py:264–269`, `:291`, `:322–337`.

The prefill probabilities use the full-artifact chat prompt, but replacements are generated with a different unit-specific prompt. They are therefore not samples or maximizers of the same conditioned distribution. Greedy token selection does not maximize sequence probability: `P(a)=0.6`, `P(b)=0.4`, `P(x|a)=0.51`, `P(x|b)=0.99` yields greedy `ax` probability `0.306`, below `bx` probability `0.396`, even with equal edit penalties.

The `delta_causal = 2.5` rule can retain a unit after its local certificate fails. The CPU check changes its local copy probability from `0.8` to `0.4` with an unambiguous boundary. Its envelope changes from `-1.386294` to `0.405465`. At `lambda=0.1`, the alternative has a positive penalized log gain `0.305465`; the shift `1.791759` is below `2.5`, so the implementation unlocks nothing. A fixed shift threshold cannot preserve the claimed certificate.

There is also a forced edit when the largest supposedly certified envelope exceeds `-1.25`. These thresholds may be studied as explicit heuristics, but contradict “zero heuristics.” Theorem 2 currently states a decision policy, not a soundness, optimality, or necessary-scope theorem. There is only one causal recheck; later causal/compiler rewrites do not trigger a complete fixed-point likelihood re-evaluation.

### P1 — The compiler indicator in the posterior is not enforced as a hard feasibility constraint

**References:** `cell_00.md:14`; `source/scopelock_map/compiler_oracle.py:38–90`, `:142–143`; `source/scopelock_map/decoding_methods.py:465–486`.

The final method returns the edited artifact even when introduced errors remain. Pre-existing errors are subtracted, whereas the mathematical indicator requires the whole candidate's oracle to be `OK`. Missing, failed, or timed-out Pyright can produce an empty diagnostic list. These are different feasibility semantics.

A copy certificate also needs a feasible copied competitor. If the copied program has LM probability `0.99` but validity zero, its posterior mass is zero. A feasible alternative with probability `0.01` and penalty `0.85` has positive mass `0.004274`; copying cannot dominate it. No local probability bound overrules a hard validity indicator.

This finding concerns mathematical feasibility; compilation alone would still not establish the instruction's functional correctness or semantic preservation.

### P1 — Unit/token alignment and termination events do not meet the bound's premises

**References:** `source/scopelock_map/llr_gate.py:128–154`, `:157–168`, `:211–247`.

Tokens are assigned to units whenever their character offsets overlap. A token crossing an AST boundary can therefore enter both units' probability products. For source `x = 1\ny = 2\n`, offsets `(0,5),(5,7),(7,12)` assign token 1 to both unit index lists `[0,1]` and `[1,2]`. The resulting products are not probabilities of disjoint editable unit sequences. Missing offsets fall back to token zero, and the decoding fallback does not verify an exact source round trip.

The stop-token helper retains the first token of every encoded stop string. If `\n``` ` is tokenized as newline followed by a fence, newline alone is treated as a completed stop. A CPU mock demonstrates tail masses `EOS=.01`, newline `.8`, complete fence `.1`, other `.09`: the helper counts `.91` as immediate stopping mass although only `.11` immediately completes a recognized stop. A future newline continuation is not already a termination event. This is a conditional implementation counterexample for multi-token stopping strings; it is not a measured tokenizer result.

Token-boundary alignment and genuine terminal events must be established before applying a token-sequence theorem to source units.

### P1 — The supposed AST partition can overlap and fail identity reconstruction

**References:** `source/scopelock_map/ast_units.py:93–101`, `:167–190`; `source/scopelock_map/decoding_methods.py:103–118`.

For the valid source `x=1; y=2\n`, both assignments receive the full-line span `[0,9)`. Calling `splice_edited_units(partition, {})` returns the line twice. Thus even an identity edit changes the program. The decomposition underlying the structural prior is not a disjoint partition, and frozen-byte preservation is false on this supported input. Character/byte-correct AST offsets or conservative merged units, plus explicit interval validation, are required.

### P2 — “Exact” and “strictly tighter” need qualification

**References:** `source/scopelock_map/llr_gate.py:17`, `:61–124`; supplied test `source/tests/test_scopelock_map.py:106–116`.

The tree expression is an upper envelope, not generally the actual maximum alternative likelihood. It can equal the union bound (one-step binary choice), so “strictly tighter” is false without an additional condition. Computation uses floating-point logits, clamps probability calculations, rounds reported fields to six decimals, and increases the reported union value if the numerical inequality fails. There is no interval/error-bound certificate near the decision threshold. The tests allow tolerances and are finite evidence, not a proof of an unrestricted exact certificate.

## What is mathematically defensible

Fix a conditioning token prefix `h`. Let the copied terminated token string be `y_1 ... y_M`, and let the competing terminated strings form a prefix-free set containing it, for example by using a reserved true terminal unavailable inside content. Let `q_t=P(y_t|h,y_<t)` and `a_t=max_{v != y_t} P(v|h,y_<t)`, with positive copied probabilities.

Every distinct competitor first diverges at some `t <= M`. Its probability is at most `(product_{s<t} q_s) a_t`, because the remaining conditional continuation probability is at most one. Dividing by `p_copy=product_{s<=M}q_s` and taking logarithms gives the stated tree upper bound. Furthermore,

`max_t [(product_{s<t}q_s)a_t] <= sum_t [(product_{s<t}q_s)(1-q_t)] = 1-p_copy`.

This proves the non-strict comparison with the union envelope. If all alternatives pay the same local edit penalty `lambda*w`, a strict envelope margin below that penalty proves local dominance for this fixed prefix, terminated candidate language, and feasible copied competitor. It says nothing about a later source suffix, changed earlier prefixes, a different generation prompt, or whole-program optimization.

A single teacher-forced causal forward pass can evaluate the copied token-path conditionals under a fixed tokenized prompt. That is the legitimate one-pass capability here. It does not evaluate arbitrary altered prefixes or certify the missing global suffix effect.

## Minimum honest replacement and required tests

The minimum safe change is to expose teacher-forced likelihood values as **localization diagnostics** and remove `certified_map_copy`, global MAP, exact optimality, and zero-heuristics claims. Keep actual generation, compiler/functional validation, failures, and costs as empirical outcomes. Do not relabel a diagnostic threshold as a proof.

If retaining a finite MAP claim, freeze a finite candidate set independently, use one fixed common full-artifact prompt and declared tokenization/true EOS, score every complete candidate, compute the declared block-edit prior from a valid stable correspondence, and apply an explicit fail-closed feasibility oracle. Return the best scored feasible member **within that enumerated candidate set**, with score gaps/tie tolerance and all rejected/UNKNOWN candidates recorded. Float inference does not justify an exact real-arithmetic claim without an error model. Such finite scoring does not establish unrestricted global program MAP or minimum semantic edit size.

Required regression checks:

1. Preserve the ordinary-boundary prefix counterexample as a rejection test for any future local-certificate API.
2. Compare complete candidate scoring against exhaustive tiny rational probability tables; include the suffix reversal and greedy failure above.
3. Bind the same prompt, tokenizer revision, complete token sequence and EOS across candidate scores; reject noncanonical/unsupported boundary mappings.
4. Reject overlapping spans, semicolon overlaps, duplicate/ambiguous identities, and failed identity reconstruction before any gate or splice.
5. Treat multi-token stop strings with stateful sequence matching; never promote their first token to a terminal.
6. Mark unavailable/failed compiler checks UNKNOWN and reject infeasible final candidates; separately state whether pre-existing errors are tolerated.
7. Revalidate any claimed local certificate whenever its conditioning prefix changes, without a shift-size exception; otherwise retain only diagnostic wording.
8. Do not accept numerical near-ties as strict dominance without a declared conservative margin or interval bound.

## Reproduction

From this review directory:

```bash
PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=source \
  /workspace/scratch/b6db32a68457/scopelock-experiments/.venv/bin/python auditor/check_counterexamples.py
```

Results: nine checks passed, including seven concrete failure demonstrations, a separate greedy example, and a qualified prefix-free positive control as itemized in `counterexample_results.json`. The provided two math tests also pass (`supplied_math_test_output.log`); their restricted premises explain why they do not catch these failures. No inference or benchmark result has been fabricated.
