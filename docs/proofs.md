# ScopeLock V2 theorem statements and proofs

These are model-relative results. The standard closure and optimization facts
provide correctness obligations for the implementation; they are not presented
as new graph-theoretic discoveries. None guarantees that an arbitrary LLM
returns a correct edit. The finite model and certificate semantics are defined
in `formal_model.md`.

## Theorem 1 — Termination of mandatory closure

Let \(V\) be finite, let \(S\subseteq V\), and let \(M\subseteq V\times V\)
be a fixed set of activated mandatory implications. Initialize a visited set
with \(S\), enqueue each seed once, and repeatedly remove a queued vertex and
enqueue each of its previously unvisited successors. This worklist terminates
after at most \(|V|\) removals and discovers the fixed point of \(T_M\).

**Proof.** A vertex is enqueued only when first added to the visited set.
The set only grows and is contained in finite \(V\); therefore at most
\(|V|\) vertices can be enqueued or removed. When the queue is empty, every
visited vertex has been processed and every successor is visited. The result
contains \(S\) and is closed under \(M\), hence is a fixed point of \(T_M\).
Every discovery is a seed or a successor of an already discovered vertex, so
it belongs to an iterate of \(T_M\); no vertex outside their union is added.
Thus the result is exactly the fixed point reached from \(S\). Cycles do not
change the argument because already visited vertices are never re-enqueued.
\(\square\)

## Theorem 2 — Least-fixed-point minimality and witness checking

Under Theorem 1's assumptions, the result \(R_A\) is contained in every
\(X\subseteq V\) such that \(S\subseteq X\) and
\((u\in X\land (u,v)\in M)\Rightarrow v\in X\).
Consequently \(R_A\) is the unique least such region. For nonnegative additive
weights, its cost is no greater than the cost of any such \(X\).

**Proof.** Seeds belong to \(X\). Inductively, if every vertex discovered so
far belongs to \(X\), a newly discovered successor belongs to \(X\) by closure.
Therefore every vertex of \(R_A\) belongs to \(X\). Theorem 1 shows that
\(R_A\) itself satisfies the constraints, so it is the unique least element.
Adding vertices with nonnegative weights cannot lower cost. \(\square\)

**Certificate corollary.** A checker can establish the same result without
rerunning the generator's traversal. Check that a witness set \(W\) contains
the seeds, is closed under every activated implication, and that each non-seed
in \(W\) has a valid directed seed-to-vertex path of recorded edge identifiers.
The first two conditions imply \(R_A\subseteq W\) by the theorem. Every path
implies its endpoint is in \(R_A\), so \(W\subseteq R_A\). Thus
\(W=R_A\). Reject missing, inactive, disconnected, cyclic, or incorrectly
terminated witness paths. This is the Level A check in
`verify_region_certificate`.

This theorem does not compare models with different active edges, different
seeds, or alternative repairs. It does not establish global semantic
minimality.

## Theorem 3 — Soundness of finite-model minimum-cost certification

Let a validated finite repair model have \(n\) units and constraints \(C\)
as defined in `formal_model.md`. Let \(w_u\) be nonnegative integers and let
\(K(R)=(\sum_{u\in R}w_u,|R|,\operatorname{sorted}(R))\), ordered
lexicographically. Suppose the independent checker:

* binds the expected model and graph digests, seeds, objective and tie rule;
* evaluates seed, forbidden-unit, mandatory, and alternative-choice constraints
  directly for every subset of \(V\);
* confirms the reported region satisfies \(C\) and attains the least key
  among all feasible subsets; and
* validates the declared cost, active obligations, and choice/path witnesses.

If it returns `CERTIFIED_OPTIMAL`, the reported region is the deterministic
minimum-cost feasible permission region of that finite model. If it returns
`CERTIFIED_INFEASIBLE`, no region in that model is feasible.

**Proof.** Every Boolean assignment to the \(n\) permission variables
corresponds to exactly one subset of \(V\), and complete enumeration examines
all such assignments. The checker's predicate is the conjunction of the four
families of constraints in \(C\), with each triggered repair accepted exactly
when at least one finite choice predicate holds. Thus the accepted subsets
are precisely the feasible subsets. Taking the least key of that finite set
therefore attains the stated minimum and resolves all ties deterministically.
If the set is empty, no feasible assignment exists. The checker compares the
claimed result to this independently computed result; altering the claimed
cost, region, constraints, or required evidence cannot establish a different
optimum. \(\square\)

**Scope.** This theorem assumes the expected finite model and authorized seeds
are the ones the caller intends to certify. A digest detects a changed model;
it does not validate a dependency analysis or authorization policy. A feasible
permission choice does not imply that its adapter or implementation exists.
Realized repair postconditions require separate evidence. If fewer-cost
solutions are ruled out only by an unchecked solver response, the theorem
does not apply and the implementation labels the result `FEASIBLE`.

## Theorem 4 — Complexity of closure and alternative-aware optimization

Let \(n=|V|\), \(m=|M|\), and let \(L\) be the total number of unit-literal
occurrences in the alternative predicates and triggers. Let \(W\) be the
total length of the explicitly materialized inclusion paths.

1. Mandatory worklist reachability uses \(O(n+m)\) graph operations and
   \(O(n+m)\) storage. Materializing the current per-unit path lists adds
   \(O(W)\) time and storage. In a long chain, \(W=\Theta(n^2)\). This
   implementation does not claim a linear-size path certificate in that case.
2. Checking one permission assignment takes \(O(n+m+L)\) operations, apart
   from the bit complexity of integer weight arithmetic. Complete enumeration
   therefore takes \(O(2^n(n+m+L))\) operations, plus certificate checking and
   integer costs. The independent verifier has the same exponential worst-case
   time. Its compact certificate does not make verification polynomial time.
3. The decision problem “does a feasible region of cost at most \(k\) exist?”
   is NP-complete, even with unit weights, no mandatory edges, no seeds, and no
   forbidden units. Consequently general alternative-aware optimization is
   NP-hard.

**Proof.** For (1), each vertex is processed once and every outgoing edge is
examined once. Copying the path prefixes and checking the resulting witnesses
accounts for their explicit output length \(W\). For (2), evaluate the listed
constraints and sum the selected integer weights for each of \(2^n\)
assignments. For (3), a proposed region is checked in polynomial time, so the
decision problem is in NP. Reduce vertex cover: create one unit for each
vertex of an arbitrary undirected graph. For every edge \(\{u,v\}\), create
an always-triggered repair obligation with two choices, requiring respectively
\(\{u\}\) or \(\{v\}\). All weights are one. A feasible permission region
is exactly a vertex cover, and its cost is its cardinality. Thus a region of
cost at most \(k\) exists exactly when a vertex cover of size at most \(k\)
exists. The construction is polynomial. \(\square\)

Z3 optimization is a practical search backend, not a claim of polynomial
complexity. Timeouts and unchecked solver infeasibility are explicit unknowns.

## Theorem 5 — Termination of a budgeted adaptive refinement loop

Assume the adaptive driver has finite generation budget \(B\), finite
refinement budget \(J\), terminating or timeout-bounded optimizer/generator/
validator calls, and a finite initial artifact/unit universe. On each
nonterminal iteration it either consumes a generation attempt or adds a
previously unseen validated refinement while consuming a refinement allowance.
It does not reset either allowance. It records repeated candidates under a
fixed model digest and rejects refinement cycles. Then the driver terminates
after at most \(B+J\) such nonterminal operations, either with a validated
result or an explicit failure/abstention.

**Proof.** The nonnegative integer variant
\((B-b)+(J-j)\), where \(b\) and \(j\) count consumed allowances,
strictly decreases at every nonterminal operation. Its initial value is
finite and it cannot decrease below zero. Each individual call terminates
by assumption. Therefore the loop cannot execute infinitely many operations.
Repeated-candidate and cycle detection can terminate it earlier. \(\square\)

**Refinement qualification.** A candidate-specific failed test does not prove
that every candidate in the current region must fail. Such a failure may
justify another bounded attempt in the same region, but not a new mandatory
obligation. Only independently justified model obligations may be added as
proven constraints. Adding constraints monotonically shrinks the feasible
assignment set; it does not require successive optimal regions to be nested,
because a different repair alternative may become preferable. The theorem
guarantees termination, not successful repair or general semantic soundness of
automatically inferred refinements.

The implemented driver charges every generator invocation, including an
exception, to the global generation allowance. A candidate may be reconsidered
after a genuinely new model digest, but not repeatedly under the same model.
The default necessity checker requires a finite truth-table justification
against a declared repair catalog; an ordinary failed candidate is not such
a justification. Duplicate or replacement obligations do not constitute a
valid monotonic refinement.

## Theorem 6 — Structural preservation and boundary non-escape

Let the authorized original source intervals be valid, disjoint, and ordered.
Let \(F_0,\ldots,F_k\) be the intervening immutable source strings and
\(H_1,\ldots,H_k\) the accepted replacement strings. Suppose assembly is
defined only by concatenation

\[
Y'=F_0\Vert H_1\Vert F_1\Vert\cdots\Vert H_k\Vert F_k,
\]

with no interpretation of generated text as commands to modify source outside
these intervals, no normalization of the frozen strings, and strict validation
of authorized unit identities, replacement boundaries, and final structure.
Then each frozen span has exactly the same UTF-8 bytes in the assembled
artifact. No generated replacement can erase or substitute those bytes through
this assembly operation.

**Proof.** Every \(F_i\) is an unchanged operand of a fixed concatenation.
Concatenation copies its code points in order and does not interpret the
contents of adjacent operands. Encoding identical strings with the same
UTF-8 encoding yields identical byte sequences. The fixed operand ordering
and validated intervals rule out overlap or replacement of a frozen operand.
Replacement validation rejects rather than sanitizes attempts to substitute
unauthorized structural units. \(\square\)

This is a source-byte and structural-boundary result. A generated expression
can change runtime behavior through shared state or calls while all frozen
bytes remain identical; Theorem 8 requires additional assumptions.

## Theorem 7 — Token-level decoding soundness relative to the implemented grammar

Let \(\Gamma\) be a supported grammar and dependency-conditioned constraint
language, and let a tokenizer map generated token sequences to bytes. Assume:

1. The grammar engine's token-byte matcher correctly determines all allowed
   token transitions from its current parser state, including multi-character
   tokens and incomplete UTF-8 prefixes.
2. At every generation step, the logits processor masks every disallowed
   token to negative infinity; selection cannot bypass that mask.
3. Every emitted token updates the same parser state exactly once; special
   tokens cannot bypass validation, and EOS is allowed only in an accepting
   state with a complete valid UTF-8 string.
4. Generation that reaches its length limit without acceptance is rejected;
   generated bytes are reconstructed without lossy replacement or cleanup.
5. Constraints outside \(\Gamma\)'s supported incremental semantics remain
   explicit post-generation obligations.

Then every accepted completed hole belongs to the language enforced by
\(\Gamma\) and satisfies its encoded dependency constraints.

**Proof.** Initially the parser is in its initial state. Inductively, the next
selected token is allowed by the mask, so matcher correctness implies its
byte sequence is a valid transition to another viable parser state. This
includes a token containing several grammar characters; the matcher processes
its entire byte sequence. The invariant therefore holds after every emitted
token. A successful completion requires an accepting state, valid complete
UTF-8, and a permitted termination. Hence the accumulated bytes are a member
of the grammar language. Constraints represented by that language hold by its
definition. Rejected or incomplete sequences imply no positive result.
\(\square\)

This result is conditional on the established grammar engine and tokenizer
bridge, not a newly proved implementation of their internals. The supported
ScopeLock fragments and exact enforced interfaces must be listed by the
decoder. It does not prove arbitrary Python, SQL, or Terraform semantics, nor
does it convert post-generation-only checks into token-time guarantees.

The decoding integration uses the established XGrammar token-byte matcher;
the engine version is recorded separately from ScopeLock's generated
dependency-conditioned grammars and strict assembly. Its scoped Python
grammar is function-only with bounded indentation; the SQL and resource-block
grammars are restricted fragments. Unsupported source or constraint forms
must cause abstention, not an unmasked fallback.

## Theorem 8 — Conditional semantic non-interference for declared observations

Model original and edited artifacts as labelled transition systems
\(\mathcal P\) and \(\mathcal P'\). Let \(O\) be an explicitly declared
projection of protected observations. Let \(I\) be a relation between their
states. Assume:

1. The dependency/effect model is sound for the supported execution fragment:
   every interaction capable of changing \(O\) is represented or excluded by
   an explicit assumption.
2. Compared initial states satisfy \(I\), and protected source spans are
   unchanged.
3. For every pair of related reachable states, each protected or cross-region
   transition has a matching transition (or permitted finite silent sequence)
   in the other execution with equal protected observation and related
   successor states. Declared cross-region contracts establish this relational
   simulation in both directions where trace equivalence is claimed.
4. Edited internal transitions either have matching observations under the
   same relation or are observationally silent and preserve \(I\).
5. External inputs and nondeterministic choices are coupled as declared;
   any termination, fairness, and stuttering conditions needed for the claimed
   trace domain are satisfied.

Then the compared executions have identical protected observations over the
declared finite trace domain. With the additional stated infinite-trace
conditions, the same conclusion extends to that declared infinite domain.

**Proof.** Start from the related initial states. Induct on matched transitions.
Assumption 3 supplies matching observations and related successors for
protected and boundary transitions. Assumption 4 supplies the same property
or preserves the relation through allowed silent steps for edited internal
transitions. Thus after every finite matched prefix the observation sequences
are equal and the states remain related. Coupling in assumption 5 fixes the
admissible comparisons. This establishes equality for every finite prefix in
the declared domain. Extension to infinite traces requires the additional
progress/fairness conditions to exclude an unmatched infinite silent suffix;
it is not implied by finite tests. \(\square\)

**Required exclusions or explicit models.** Mutable shared state, aliasing,
dynamic dispatch, reflection, metaprogramming, external APIs, environment
variables, exceptions, arithmetic overflow, timing, concurrency, and
nondeterminism must be included in the relation/effect model if they can affect
the chosen observations. Otherwise the relevant obligation is `UNKNOWN` or
the edit is rejected. The implementation's bounded symbolic fragment may
establish individual relational properties under narrower assumptions. A
finite differential or property-based test supports `TESTED`, not this
universal theorem. A syntactic interface check alone does not establish
assumption 3.

### Implemented semantic evidence boundaries

The symbolic Python verifier targets pure top-level functions with integers
and Booleans over finite declared input domains. Its intended fragment
contains addition, subtraction, multiplication, comparisons, Boolean-sorted
connectives, unary operators, local assignments, conditionals, returns,
conditional expressions, and acyclic direct positional function calls.
Literal integer/Boolean positional defaults support compatibility adapters.
It excludes floating point, division/modulo, loops, imports, classes, mutable
values, global state, aliasing, reflection, dynamic dispatch, external calls,
and nondeterminism. Integer arithmetic is mathematical and unbounded; execution
time and resource use are not observations. A bounded `PROVED` outcome assumes
the AST-to-formula translation and the trusted SMT solver are correct. A fresh
solver run in the verifier re-establishes the query result; the current
implementation does not check an independently exported SMT proof trace.

SQL differential checks compare schemas and exact rows under declared order
or multiset semantics on freshly constructed SQLite fixtures. They establish
`TESTED` evidence for those database instances only, not equivalence over all
database states or all SQL implementations. Infrastructure checks compare
declared literal-path invariants in parsed HCL; interpolation or provider-state
properties outside the model are `UNKNOWN`. Separate sandboxed Python
differential execution records finite return/exception comparisons as
`TESTED`; it does not prove absence of all side effects. These mechanisms must
retain their domain and status in every certificate.

## Proof-to-implementation audit boundary

The region optimizer and independent checker implement Theorems 1–4 directly
for their finite permission model. Theorems 5–8 are correctness specifications
for the adaptive driver, strict assembler, grammar bridge, and contract
verifiers under their explicit preconditions. Before a manuscript claims an
end-to-end theorem instance, the independent audit must verify that the run
records establish those preconditions and identify the supported fragment.
An unverified assumption, an unresolved dependency, a finite test, or an
unchecked solver answer cannot be silently promoted into a proved end-to-end
semantic guarantee.
