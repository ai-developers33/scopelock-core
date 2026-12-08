# Dependency and optimizer audit — V2.1

This audit evaluates the supplied implementation in `source`, then separately tests targeted repairs in `revised`. The submitted source is unchanged. Tests parse/compile literal Python or solve finite numerical models; they do not execute model outputs, invoke a GPU, or establish experimental effectiveness.

## Findings on the frozen submission

| Priority | Finding and evidence | Submitted location | Disposition |
|---|---|---|---|
| P1 | ALWAYS, unknown, and state obligations were gated on interface-change prediction. All three two-node probes omitted the mandatory dependent; an optional edge was nevertheless followed. | `source/scopelock/closure.py:183`, `:359` | Repaired activation handling and worklist; optional and SCC metadata no longer become mandatory obligations. |
| P1 | Recursive SCC extraction failed for a 1,100-function chain with `RecursionError`. | `source/scopelock/pdg.py:236` | Replaced SCC traversal with an iterative algorithm. |
| P1 | SQL target heuristics replaced mandatory seed requirements with an upstream-or-downstream disjunction, then rewrote certificate seed identities. Probe omitted `source_orders`. | `source/scopelock/region_optimizer.py:238`, `:718` | Strict seed constraints now remain singleton clauses. The example abstains as infeasible under this conservative model; no semantic task redirection is claimed. |
| P1 | Solver timeout status 1 was reported as `INFEASIBLE_PROTECTED_CONFLICT`, even with no protected units. | `source/scopelock/region_optimizer.py:628` | Unknown/time-limited outcomes remain `UNKNOWN_SOLVER`; actual status and message are recorded. Rounded incumbents are checked against bounds, integrality, and all linear constraints. |
| P1 | A 13-unit numerical solution was labelled `CERTIFIED_OPTIMAL` solely from the same solver's primal/dual bound. There was no independent proof. | `source/scopelock/region_optimizer.py:668` | Larger results now carry `FEASIBLE`. Small-model exhaustive checks are scoped to the declared numerical model. |
| P1 | A candidate-specific failure at `caller_zeta` selected sibling `caller_alpha`, declared insufficient scope, and refuted an entire producer mode. Retry exhaustion also manufactured mode refutations. | `source/scopelock/adaptive_closure.py:133`, `:470`, `:533` | Referred to the independent reviewer, who owns this module. Revised controls confirm no automatic scope expansion or mode refutation from the candidate failure. |
| P1 | Six mutation method names did not cover `values.sort()`, aliases, descriptors, or general attribute effects. | `source/scopelock/pdg.py:545` | Revised graph conservatively marks attribute calls/access, alias/subscript mutations, imports/module effects, and unsupported defaults unresolved; closure abstains. Independent semantic/kernel fixes belong to the reviewer. |
| P2 | Every advertised diamond inequality is implied by an existing propagation inequality. Exhaustive Boolean control excludes zero of six base-feasible assignments. | `source/scopelock/region_optimizer.py:328`, `:354`, `:601` | Redundant generated rows removed. They cannot support a new coupling or non-submodularity claim. No replacement semantics was invented. |
| P2 | Named objectives are augmented proxy costs, not literal editable-unit/token/byte counts. Header uses the first physical source line and lexical regex; boundary weight is a fanout-normalized lexical proxy, not measured RVC overhead. Additive index epsilon is not a lexicographic tie-break. | `source/scopelock/region_optimizer.py:133`, `:158` | Formula/limitations are now explicit in `objective_definition`; small enumerated optima use explicit deterministic region/mode ordering. Exact named-only objectives and measured verification cost remain outstanding research work. |
| P2 | The small-instance comparison enumerates mode/subset assignments of four canonical fixtures. It does not exhaust all small graph instances and shares model/cost construction. | `source/scopelock/semantic_cut.py:199`, `source/scopelock/region_optimizer.py:755` | Claims must remain fixture- and finite-model-specific. Independent audit oracle supplied separately. |

## Positive controls

The independent oracle enumerated all four node modes on 24 abstract graphs of three to five units, for each of five objectives. All **120/120** numeric optimum/feasibility comparisons matched the submitted implementation; all **120/120** matched after repairs. The oracle does not call the submitted cost, compatibility, or exhaustive-search helpers. This is independent validation of the declared numerical formulation, not a proof of semantic repair feasibility or effectiveness on public benchmarks.

A real protected-conflict example returned no editable region. The live runner calls the adaptive path, rather than presenting a fixture-only optimizer as live integration. Static inspection of the original runner found the pre-delivery oracle and a separate posthoc held-out oracle callsite; this is code-flow evidence, not proof that arbitrary callback definitions are leak-free.

## Revised locations and test evidence

- `revised/scopelock/closure.py:184`: active mandatory obligations; `:335`: bounded state-aware worklist; `:386`: witness follows the actual activated edge; `:393`: unknown-effect abstention.
- `revised/scopelock/pdg.py:218`: digest binds source, effects, costs, and unresolved diagnostics; `:246`: iterative SCC; `:367`: Python compiler scope validation without execution; `:497`: default-expression signature binding; `:556`: conservative attribute-call effects; `:675`: unsupported module-scope effects.
- `revised/scopelock/region_optimizer.py:125`: exact declared proxy formula; `:243`: mandatory seeds; `:329`: redundant diamonds removed; `:369`: unconditional fixed-point processing; `:593`: incumbent validation; `:614`: solver uncertainty; `:654`: feasible-only larger models.
- `fixed_tests/test_graph_fixes.py`: **14/14** ordinary-entry-point regression tests, including 1,100-unit propagation, cycles, disconnected units, multiple targets, mandatory SQL conflict, safe solver outcomes, and evidence status.
- `results/dependency_repair_regressions.json`: **24/24** additional safe AST and numerical controls. Source hashes match the original audit snapshot.
- `results/optimizer_audit.json`: preserved original red probes and the original independent 120-case oracle comparison.
- `results/optimizer_repair_controls.json`: corresponding revised comparison and control outcomes. Its inherited line labels refer to original findings, not current revised line numbers.

Reproduce with `v21-review/.venv/bin/python -m unittest discover -s v21-review/fixed_tests -p test_graph_fixes.py -v`, plus `v21-review/.venv/bin/python v21-review/probes/optimizer_audit.py`, `optimizer_repair_controls.py`, and `dependency_repair_regressions.py` in that probe directory.

## Remaining limitations

1. The graph is a conservative static index with explicitly unsupported Python effects and regex-based SQL/IaC extraction. These repairs do not make it a complete dependence/effect model for arbitrary Python, SQL, Terraform, repositories, or external services.
2. Region optimality is relative to the numerical permission/mode model. Actual adapter/interface-preserving realizations still need verified task semantics. Protected-conflict infeasibility is model-relative, and larger HiGHS infeasibility reports are not independently certified proofs.
3. This implementation no longer claims target disjunction or novel diamond coupling. A genuine alternative-realization model needs explicit task obligations and checkable universal evidence before being introduced.
4. Candidate-specific retries cannot establish universally necessary scope expansion. The revised safe loop may abstain where a richer, independently justified refinement system could succeed.
5. Exact literal size objectives, genuine model-token counts, measured verification costs, large-instance proof artifacts, and an independent certificate microkernel for optimizer mathematics remain future work. The current graph/model digest is stronger, but a digest is not a proof.
6. These are CPU mechanism/regression results only. No live-model, benchmark success, speedup, or journal-readiness conclusion follows from the counts above.
