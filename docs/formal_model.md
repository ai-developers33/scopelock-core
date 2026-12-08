# ScopeLock V2 finite repair and preservation model

This document defines the implemented permission optimizer. Its optimization
domain is finite and explicit. It does not claim a globally smallest semantic
change to an arbitrary program. Standard reachability, Boolean optimization,
and grammar masking are established components; their use alone is not a new
theoretical result. The research hypothesis concerns their integration with
auditable repair alternatives, adaptive obligations, and edit certificates.

## Artifacts, dependency models, and authorization

An original artifact is a Unicode source string with a specified UTF-8 byte
encoding. Its structural extraction yields a finite set of units
\(V=\{v_1,\ldots,v_n\}\), source intervals, and typed dependency edges
\(E\). An edge records a producer, a consumer, its dependency type, provenance,
and any activation condition. Source intervals are part of the assembly model;
graph edges are part of the effect/permission model. Neither implies the other.

The mandatory seeds \(S\subseteq V\) are independently authorized targets.
An editable region \(R\subseteq V\) grants permission to replace units; it does
not require every authorized unit to change. Protected units are \(F=V\setminus
R\). An optional set \(P\subseteq V\) is forbidden from being unlocked even
if another constraint would require it. In that case the problem may be
infeasible. An unresolved dependency is evidence of incomplete modeling; it is
not equivalent to the absence of a dependency. The higher-level policy must
conservatively include a justified obligation or abstain.

The optimizer receives a *frozen* activation decision for every obligation.
For example, an edge may record the condition `signature_changed(api)` and an
explicit `active` Boolean. The optimizer does not decide whether the condition
is semantically true. The caller and edit verifier must establish or qualify
that decision. Changing it changes the model digest.

## Level A: mandatory closure

Let \(M\subseteq V\times V\) be the activated mandatory implications. Define

\[
T_M(X)=S\cup X\cup\{v\mid (u,v)\in M\land u\in X\}.
\]

The least fixed point is \(R_A=\bigcup_{k\geq0}T_M^k(S)\). It is contained
in every region containing the seeds and closed under the same activated
implications. This is a least region under set inclusion; it also minimizes
every nonnegative additive cost over that restricted closure problem.

`certify_mandatory_closure` records seed-to-unit edge paths, the activated
obligations, and the model digest. Its status is `CERTIFIED_LEAST_CLOSED`.
It deliberately records violations of the *full* alternative-repair model
separately. A Level A certificate alone does not establish alternative repair
feasibility, absence of forbidden units, or semantic preservation.

## Level B: alternative repair obligations

Let \(x_u\) be a Boolean indicating that unit \(u\) may be edited. Each
activated repair obligation \(r\) has a conjunctive trigger \(T_r\subseteq V\)
and a finite set of choices \(A_r\). An empty trigger is always true. Choice
\(a\in A_r\) declares required editable units \(U_{r,a}\), required protected
units \(P_{r,a}\), and identifiers of repair postconditions that must be checked
after generation. Its permission predicate is

\[
Q_{r,a}(x)=\bigwedge_{u\in U_{r,a}}x_u\ \land\
\bigwedge_{p\in P_{r,a}}\neg x_p.
\]

The finite constraint system is

\[
C(x)=\left(\bigwedge_{s\in S}x_s\right)\land
\left(\bigwedge_{p\in P}\neg x_p\right)\land
\left(\bigwedge_{(u,v)\in M}(x_u\Rightarrow x_v)\right)\land
\left(\bigwedge_r\left[\left(\bigwedge_{u\in T_r}x_u\right)
\Rightarrow\bigvee_{a\in A_r}Q_{r,a}(x)\right]\right).
\]

An activated obligation with an empty choice set forbids its trigger from
being wholly editable. Choices may conflict with other obligations, including
forbidden-unit constraints, and therefore may make the model infeasible.

An API repair can offer two permission choices: authorize its affected callers,
or authorize an adapter unit. A third choice can authorize only the API unit
and require a checked compatibility postcondition. This representation
**does not synthesize an adapter and does not prove that the compatibility
postcondition is realizable**. The certificate exposes the chosen
`contract_ids`; an edit-level verifier must establish their realization.
Without that evidence, permission feasibility must not become a semantic
certification claim. The current implementation solves the declared finite
permission model, not unrestricted program synthesis.

For a declared nonnegative integer weight map \(w\), solve

\[
R_B^*\in\arg\min_{R\subseteq V:C(1_R)}\sum_{u\in R}w_u.
\]

The complete deterministic order is: minimum weighted cost, then minimum
number of editable units, then lexicographically smallest sorted tuple of unit
identifiers. The latter two criteria break primary-objective ties only.
Nonnegative costs permit zero weights. No floating-point arithmetic is used
in cost comparisons.

## Implemented objectives and provenance

| Objective key | Meaning | Evidence required for a source-based claim |
|---|---|---|
| `units` | One per editable unit | Unit identities and authorization |
| `source_tokens` | Declared integer token count for each original unit | Exact tokenizer/counting rule and revision; recompute counts when verifying that claim |
| `source_bytes` | Declared UTF-8 byte count for each original unit | Recompute `len(unit_source.encode('utf-8'))` |
| `risk` | Declared integer or fixed-point risk weights | Weight construction, scale, and engineering rationale |
| `criticality` | Declared integer or fixed-point dependency-criticality weights | Graph measure, scale, and graph provenance |

The optimizer requires a complete weight map for every selected non-unit
objective. It rejects negative, floating-point, Boolean, or missing weights.
It proves statements relative to the supplied weights. A digest binds those
weights but cannot establish that a claimed tokenizer, risk assessment, or
criticality analysis is correct. Such provenance is a separate verification
obligation.

## Certificate and solver semantics

For at most 20 units by default, the optimizer examines all \(2^n\) subsets.
The certificate contains the model and graph digests, seeds, selected region,
active obligations, mandatory inclusion paths, choice witnesses, objective,
cost, tie rule, and enumeration coverage counts. The independent checker
re-evaluates the finite model using a separate set/combinations implementation
and exhaustively establishes the optimum. The certificate is compact because
the checker repeats the finite proof computation; it is not a portable SAT
proof log with sub-exponential checking time.

For larger instances, Z3 `Optimize` searches for a low-cost feasible witness.
The checker evaluates its permission constraints and cost directly. Such a
result is labelled `FEASIBLE`, even when Z3 reports successful optimization.
The implementation does not export or independently check a lower-bound SMT
proof. An unchecked `unsat` response, a timeout without a certified witness, or
an unavailable solver yields `UNKNOWN`, not certified infeasibility.

| Region result | Meaning |
|---|---|
| `CERTIFIED_LEAST_CLOSED` | Checked Level A least closure for seeds and mandatory implications only |
| `CERTIFIED_OPTIMAL` | Checked minimum under the complete declared finite model and objective |
| `CERTIFIED_INFEASIBLE` | Complete small-model enumeration found no feasible region |
| `FEASIBLE` | A checked permission witness exists; no independently checked optimality claim |
| `UNKNOWN` | The procedure abstained from establishing permission feasibility or optimality |
| `INVALID` | The independent certificate checker rejected the submitted evidence |

`rejected_alternatives` reports why a choice does not fit the **selected**
permission region, or why a different fitting choice won the deterministic
choice tie. It does not prove that the alternative is globally impossible.

The checker receives the expected model independently. A certificate must not
be accepted by trusting a model embedded by the generator without re-extracting
the graph and validating authorized seeds, assumptions, costs, and refinements.
SHA-256 digests are integrity bindings, not digital signatures or evidence
that a graph or authorization policy is sound.

## Three separate preservation claims

1. Structural preservation: every protected source span has identical UTF-8
   bytes before and after assembly.
2. Interface preservation: the explicitly modeled public signatures, schemas,
   or resource contracts satisfy their declared compatibility checks.
3. Semantic preservation: declared protected observations satisfy a relational
   contract under a stated execution model and input domain.

Each interface/semantic obligation has an evidence status: `PROVED` for a sound
verification method under explicit assumptions, `TESTED` for finite execution,
`VIOLATED` for a counterexample, or `UNKNOWN` when unsupported or unresolved.
Passing finite samples, a grammar check, an unchanged AST, or an unchanged
source span does not imply semantic equivalence. The global edit certificate
must retain these distinctions and the scope of each observation.

## Implementation map

`scopelock/dependency_constraints.py` implements immutable-model serialization,
input validation, explicit cost maps, and permission constraints.
`scopelock/region_optimizer.py` implements Level A witnesses, bit-mask exhaustive
search, Z3 optimization, and a separate certificate checker. The checker does
not call the optimizer's search routine. `tests/test_region_optimizer.py`
compares 70 seeded small random models to a third truth-table implementation
and tests objectives, ties, cycles, long chains, infeasibility, and corruption.
These are implementation checks, not LLM benchmark results or proof that a
particular extracted graph is complete.
