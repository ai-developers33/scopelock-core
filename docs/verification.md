# Verification scope and executable certificate format

ScopeLock V2 distinguishes a permission certificate from evidence that an edit is
correct. A minimum-cost editable region is a result about a declared finite
Boolean model. It does not prove that an adapter exists, that the candidate
implements an adapter, or that every observable behavior is preserved.

`scopelock.certificates.create_edit_certificate` records a candidate and invokes
the independent `scopelock.verifier` entry point. The latter re-extracts the graph,
checks the finite permission certificate, reconstructs the entire edited artifact,
and reruns declared contracts. It does not accept the producer's success flags.
The normative specification must be supplied separately. A certificate that
chooses its own empty contract list is not authoritative.

## Three distinct layers

| Layer | Implemented check | Meaning of a positive result |
|---|---|---|
| Structural | Recompute UTF-8 protected spans; reconstruct candidate from original gaps and authorized complete-unit replacements | Protected source bytes are identical under the recorded unit correspondence |
| Interface | Compare protected syntactic signatures/annotations and bind statically resolved direct Python calls | The modeled declaration interfaces and static call bindings pass; arbitrary runtime types remain a semantic obligation |
| Semantic | Named relational or target contracts, using the mechanisms below | Only those observations, assumptions and input domains are covered |

The current structural certificate requires stable unit identifiers. Renaming or
deleting a unit, inserting an additional top-level unit, or adding executable
module statements outside an existing unit is rejected. An explicit future
correspondence/insertion model is required to authorize those operations. The
certificate cannot widen its permissions by editing span positions: spans are
derived again from the original source.

### Outcome vocabulary

* `PROVED`: the implemented formal check establishes the named property under its
  explicit assumptions. The verifier reruns it.
* `TESTED`: finite concrete observations passed. This is never promoted to a
  universal mathematical proof.
* `UNKNOWN`: unsupported syntax, incomplete dependencies, solver uncertainty,
  missing contracts or unavailable execution evidence prevent the claim.
* `VIOLATED`: a concrete counterexample or failed exact check was found.

Every behavioral counterexample is initially candidate-specific. It does not
authorize a larger edit region. A separate universally justified obligation is
needed for adaptive scope expansion.

## Python symbolic fragment

The SMT translator does not evaluate candidate Python. It interprets a restricted
AST into integer and Boolean expressions. Supported programs contain top-level
pure functions; functions may use local assignments, `if`/`return`, conditional
expressions, integer addition/subtraction/multiplication, comparisons, Boolean
connectives, unary signs and negation, and acyclic direct positional calls. Literal
integer/Boolean positional defaults are supported, including calls that omit an
optional suffix. Every modeled execution path must return an integer or Boolean.

Inputs have finite explicit integer bounds or Boolean domains. Integers are
mathematical integers, with no machine overflow. Boolean-as-integer arithmetic and
implicit truthiness are excluded. Division, remainder, floating point, loops,
recursion, imports, classes, module state, mutable values, aliasing, reflection,
dynamic dispatch, calls through locally bound values, external APIs and
nondeterministic operations return `UNKNOWN`. Whole-function syntax is checked
even after a return, because unreachable yield statements and local bindings
still affect Python semantics. Both artifacts must compile. Translation is capped
at 5,000 AST nodes, 20,000 expression/statement expansions and 24 nested calls;
exhaustion returns `UNKNOWN`. There is no claim about timing, memory consumption,
or observations not listed in the contract.

`PROVED` means the violation formula is UNSAT, assuming the AST-to-SMT translation
and Z3 are sound. The query, query digest and solver version are recorded. The
independent verifier constructs a fresh query and reruns Z3. This is not an
independent SMT proof-trace checker; Z3 remains in the trusted computing base.
SAT yields witness inputs. UNKNOWN or a timeout remains `UNKNOWN`.

Example preservation contract:

```json
{
  "id": "quote_unchanged",
  "kind": "python_smt_equivalence",
  "role": "preservation",
  "unit": "quote",
  "inputs": {"amount": {"type": "int", "min": 0, "max": 100000}}
}
```

Example requested behavior contract:

```json
{
  "id": "price_with_optional_fee",
  "kind": "python_smt_property",
  "role": "target",
  "unit": "price",
  "inputs": {
    "amount": {"type": "int", "min": 0, "max": 100000},
    "fee": {"type": "int", "min": 0, "max": 1000}
  },
  "postcondition": "result == amount + fee"
}
```

The payment regression test checks `price(amount, fee=5)` as a real compatibility
alternative. It proves the requested parameterized result and checks that the
unchanged `quote(amount)` still observes the original default behavior. Merely
claiming an `adapter` permission alternative without a realized repair contract
produces `UNKNOWN`.

`python_examples` and `python_differential` run in separate isolated processes
for each artifact through the existing bubblewrap/seccomp harness. They compare
declared JSON return values and exceptions on 1–100 cases. Their status is
`TESTED`, never `PROVED`. The instrumentation assumes non-adversarial code and does
not certify absence of every side effect. Tests run in the supplied case order;
each artifact starts with a fresh process. Example:

```json
{
  "id": "price_examples",
  "kind": "python_examples",
  "role": "target",
  "unit": "price",
  "cases": [{"args": [100, 7], "expected": 107}]
}
```

## SQL and infrastructure

`sql_equivalence` creates an isolated SQLite database from each trusted `setup`
fixture and compares original/edited result rows and output names. It preserves
duplicates and compares order unless `ordered` is false. NULL is JSON null.
Writes, ATTACH, pragmas and extensions are denied while the candidate query runs.
`sql_examples` checks `expected_rows` and `expected_columns` per fixture;
`sql_schema` checks declared `columns`. An optional `unit` names an existing CTE
whose rows/schema should be observed instead of the final query. Its observation
query is reconstructed from parsed CTE definitions and a validated identifier,
without arbitrary caller-provided SQL interpolation. All positive outcomes are `TESTED`:
these fixtures are not a universal SQL-equivalence proof, another database engine,
or a provider of arbitrary external SQL function semantics. An invalid original
reference observation is `UNKNOWN`, rather than evidence against the candidate.

```json
{
  "id": "unchanged_query",
  "kind": "sql_equivalence",
  "role": "preservation",
  "ordered": false,
  "fixtures": [{"setup": "CREATE TABLE t(x INTEGER); INSERT INTO t VALUES (1),(1),(NULL);"}]
}
```

`iac_invariant` compares an original/edited literal HCL value at a declared parsed
path; `iac_expected` compares with `expected`. Interpolation, provider-dependent
references and expressions are `UNKNOWN`. Concrete literal equality is `TESTED`.
These checks do not execute Terraform plan/apply or certify deployed cloud state.
Example path for `resource "terraform_data" "service" { input = 443 }`:

```json
{
  "id": "port_unchanged",
  "kind": "iac_invariant",
  "role": "preservation",
  "path": ["resource", 0, "terraform_data", "service", "input"]
}
```

## External authority and minimality

A specification has `contracts`, `mandatory_seeds`, `graph_context`,
`dependency_conditions`, and optionally an authoritative `region_model` serialized
with `FiniteRepairModel.to_dict()`. The certificate binds the entire specification
digest, but the checker obtains the specification from its caller or `--spec`.
When supplied, `domain` and `objective` are enforced as normative requirements.
Unsupported top-level specification and contract fields are rejected; optional
descriptions belong in explicitly non-normative `metadata`. The integrated
pipeline requires both domain and objective to be stated.

`decoding_constraints` maps every authorized hole to
`{"constraints": {...}, "grammar_only": false}`. The verifier reconstructs the
grammar from the original hole and the external declaration, and uses the actual
pinned parser to recheck candidate membership. Missing parser support remains
`UNKNOWN`; a mismatched constraint or unauthorized completion is rejected.

Without an authoritative alternative-repair model, omitting an activated,
resolved, mandatory graph edge is rejected. With such a model, the checker binds
and verifies that exact finite model and explicitly lists conservative edges it
overrides. Those overrides are assumptions, not a proof that the extracted model
is semantically complete. Every chosen alternative must name existing realized
repair contracts; absent evidence becomes `UNKNOWN`.

The permission checker independently enumerates small finite models. Larger
solver solutions labeled `FEASIBLE` do not become certified optimal in an edit
certificate. Source-byte costs are recomputed from UTF-8 unit content. Source-token
costs need an independently supplied tokenizer or receive unknown objective
provenance; the bound integer-weight optimum itself remains model-relative. Risk
and criticality weights are normative declared inputs, not measured facts.

## Final certificate status

* `CERTIFIED_MODEL_RELATIVE`: the bound permission certificate and named formal
  obligations pass, with complete extraction for the declared fragment. This is
  not globally minimal semantic editing or preservation of unnamed observations.
* `VERIFIED_TESTED`: at least one accepted obligation rests on finite testing.
* `FEASIBLE_VERIFIED`: the permission witness is feasible but lacks independently
  checked optimality evidence.
* `PARTIAL_UNKNOWN`: useful evidence exists but at least one necessary obligation
  remains unknown. It is not an accepted complete result.
* `UNBOUND_SPECIFICATION`: the external normative specification is absent.
* `REJECTED`: evidence is malformed, inconsistent, forged or violated.

The report includes named protected-unit coverage. A proof of one observation
does not silently cover all protected units or all effects. Model and tokenizer
revisions, parser/solver versions, generation metadata and refinement history are
recorded separately. A final-artifact verifier cannot authenticate the historical
number of logit-mask invocations or the generation process. These remain telemetry
unless a trusted execution/logging mechanism separately establishes them.

```bash
python -m scopelock.verifier \
  --certificate certificate.json \
  --original original.py --edited edited.py \
  --instruction instruction.txt --spec specification.json \
  --out verification.json
```

CLI source reads retain CRLF and Unicode exactly. A zero exit status means the
recomputed report is accepted; UNKNOWN, unbound and rejected outcomes are nonzero.
The corruption suite covers changed artifacts, missing graph edges, false costs,
false claimed statuses, altered seeds/contracts, malformed certificates and
unauthorized edits even after an attacker recomputes the edited-artifact digest.

## Integrated editing pipeline

`scopelock.pipeline.run_proof_carrying_edit` connects the finite optimizer,
budgeted adaptive controller, three candidate verification layers, certificate
construction, and final independent verification. An injected model generator
receives `(region, attempt, public_history)` and returns a full candidate artifact.
Public retry feedback contains only whitelisted statuses, counterexample
categories/identifiers and regions. Hidden expected outputs, SQL fixtures, SMT
queries and repair catalogs are not passed to the model through feedback.

The default retries candidate-specific failures in the same region. The general
adaptive module supports finite-catalog necessity checks, but the integrated
pipeline abstains if a refined final model has not been independently replayed
against the original authoritative specification. It never silently rewrites
that specification to authorize a larger region. Such end-to-end refinement
replay remains an explicit implementation gap.

The result records every produced candidate, adaptive history, final certificate,
verifier report, and separate adaptive/certificate/verification wall times. A
repeated candidate, finite-budget exhaustion, unknown obligation or rejected
certificate produces an explicit abstention. Reference-generator integration
tests are mechanism controls, not live model inference experiments.
