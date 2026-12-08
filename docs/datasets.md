# Public benchmark preparation and evidence boundary

This is a source audit and reproducible preparation pipeline. It is not a report
of V2 model performance, an official benchmark score, or a frozen final cohort.
Every prepared task currently has `main_campaign_eligible: false`. The independent
review and executable oracle checks must precede protocol freeze and inference.

## Sources actually downloaded

The immutable revisions, URLs, file lengths and SHA-256 checksums are in
`research/dataset_registry.json`. The raw downloads are cached outside the Git
repository; the preparer verifies every cached file before using it. A mismatched
file fails rather than silently downloading a replacement. Downloaded code or
benchmark tests are never executed during dataset preparation.

| Source | Downloaded source rows | Prepared candidate rows | What those rows mean |
|---|---:|---:|---|
| CanItEdit | 105 original programs | 105 descriptive views | Original edit instructions and supplied tests; lazy/descriptive views must not be counted as independent programs |
| CodeEditorBench Plus debug | 938, including 356 Python 3 | 356 | Python adapter; other language rows counted as out of scope |
| CodeEditorBench Plus polish | 1,001, including 413 Python | 413 | Optimization task inputs; official timing evaluation not run |
| CodeEditorBench Plus switch | 1,451, including 488 Python | 488 | New requirement and public examples; reference solutions and private tests withheld |
| SWE-bench Lite | 23 development + 300 test | 323 | Native issue/commit records; repository loading/localization and official Docker harness remain required |
| Spider | 7,000 training + 1,034 validation queries | 1,281 + 175 derived edits | Deterministic numeric-threshold mutations, not original human editing tasks or official Spider scores |
| Terraform v1.5.7 source | 2 upstream fixtures | 2 development cases | Built-in `terraform_data` configuration edits; no cloud resources are deployed |

The current preparation has 3,143 candidate rows and 2,515 distinct model inputs.
There are 1,600 grouping units, but these are not all the same kind of independent
sample: Python groups are normalized source programs, SWE-bench groups are
repository/base-commit pairs, and SQL groups are databases. The manifests retain
all duplicate aliases and every excluded language count. Counting those aliases
as extra independent tasks would be incorrect.

## Licensing and provenance

* [CanItEdit](https://github.com/nuprl/CanItEdit): the pinned Hugging Face card says
  MIT, while upstream source carries BSD-3-Clause with a no-model-training
  restriction. Use it only for evaluation and retain `data/canitedit/LICENSE.UPSTREAM`.
  This project remains training-free.
* [CodeEditorBench](https://github.com/CodeEditorBench/CodeEditorBench): the main
  repository and dataset card declare Apache-2.0. Its HUSTOJ-derived evaluation
  component uses GPL-2.0. Source problem rights and the dataset's copyright
  disclaimer still apply. The pipeline references the original large private-test
  records through verified byte-offset handles instead of redistributing another
  approximately 915 MB copy of the downloaded Plus files.
* [SWE-bench Lite](https://www.swebench.com/lite.html): the benchmark provides
  300 test and 23 development instances. The SWE-bench framework is MIT; that does
  not replace each underlying repository's license. No blanket license for
  repository source is inferred from the framework license.
* [Spider data](https://huggingface.co/datasets/xlangai/spider): the author's
  dataset card declares CC-BY-SA-4.0; the evaluator repository is Apache-2.0.
  Derived editing tasks require attribution and appropriate share-alike terms.
  The manifest does not claim that a license on evaluator code covers database
  contents independently of their original terms.
* [Terraform source](https://github.com/hashicorp/terraform/tree/ee58ac1851c8a433005df9863ed47796a9f6b5e7):
  the pinned v1.5.7 revision uses MPL-2.0. `data/v2_public/LICENSE.TERRAFORM`
  retains its license. The two derived references explicitly add or change one
  `input` attribute; their fixtures contain the modified-source notice. Later
  Terraform versions have different licensing, which is not silently substituted.

## Reproduce preparation

Install the pinned Python evaluator dependencies and use an explicit download
cache. The downloaded input archives are not Git outputs.

```bash
python scripts/prepare_public_benchmarks.py \
  --cache /absolute/path/to/public-data-cache \
  --out /absolute/path/to/prepared-public-data \
  --download
```

The output has `tasks.jsonl`, `evaluator.json`, and `manifest.json`. For
CodeEditorBench, evaluator entries reference a pinned native row by source name,
byte interval, row hash, and native ID. `load_evaluator_row()` verifies the full
source hash and the row hash before returning that private evaluator record.
The native official evaluator can then consume the original record; preparation
does not replace its task semantics with a guessed Python execution convention.

`model_view()` uses an explicit field allowlist. It includes source, instruction,
repository/base commit when needed, and intentionally public examples. It excludes
reference patches, gold code, private tests, evaluator paths, native target source,
and any future unrecognized fields. Gold is not used to pick the editable unit or
repository file. SWE-bench `hints_text` is excluded from the model view as well.

The CLI records hashes of the preparer and dependency-analysis implementation. It
fails if those files change during the audit. A preparation performed while V2
is under review is explicitly marked in progress and must be regenerated before
final selection. The manifest records its output hashes for exact reproduction.

## Splits, duplicates, and exclusions

CanItEdit retains the native held-out split, with one descriptive view per
program. Identical original Python ASTs share a group (105 programs currently
produce 104 normalized-source groups). CodeEditorBench has no official
train/development subdivision for these files; the derived adapter assigns 10%
expected development share using a fixed SHA-256 rule on normalized original
source. Alternate tasks on the same source therefore cannot leak across that
split. This is an explicitly derived split, not an official CodeEditorBench split.
SWE-bench retains its official 23/300 split. Spider retains its train/validation
boundary and groups by database. Terraform's two fixtures are development only.

Deduplication is deterministic and does not discard source rows: each task records
a canonical model-input fingerprint and canonical task ID. Distinct instructions,
public examples, or repository bases remain distinct model inputs. A final
protocol must reconcile evaluator differences before merging duplicate input
rows, and state its unique task denominator. Failed model outputs must never be
removed because they are difficult or unsuccessful. All current exclusions are
input-based or infrastructure-based and precede V2 model results.

## V2 compatibility is a separate measurement

The source-only audit calls `extract_pdg(source, domain)` and records parsing,
unit count, graph digest, unresolved dependencies and declared-fragment
completeness. It does not inspect gold edits. The exact counts and source hashes are recorded in `manifest.json`. The latest
recorded development snapshot found 7/105 CanItEdit inputs and 223/1,257
CodeEditorBench Python inputs complete for its implemented dependency fragment;
later graph changes require another audit. These are coverage observations, not successful edits. Unknown inputs remain visible and cannot acquire a semantic proof merely
by excluding them from a reported table. Regenerate these counts after the graph
implementation and independent review stabilize; `manifest.json` is authoritative.

SQL graphs initially have unknown external relations because the standalone
query file lacks database schemas. The graph API accepts
`context={"external_relations": ["table_a", "table_b"]}` when those table
names have been read from the supplied database schema. The full schema is also
recorded as a model-visible input. Declaring a table exists is not a relational-equivalence proof. IaC may
similarly accept explicitly supplied `external_references`; a declaration must
not hide unresolved cloud behavior or provider effects.

## Executable oracle controls

The two Terraform cases are derived from public upstream test fixtures, not
proprietary employer code. `prepare_terraform_derived()` returns original source,
explicit edit instruction, and a separate reference edit. The target is one
literal input value; all other parsed resources and outputs are invariant.

The official [Terraform 1.5.7 binary](https://releases.hashicorp.com/terraform/1.5.7/)
is pinned by archive and binary SHA-256 in the registry. Actual controls run
`terraform validate -json` and `terraform fmt -check -diff` inside bubblewrap with
read-only mounts and a socket-denying seccomp policy. No provider downloads,
backend initialization, plan, apply or provisioner execution occurs. External
providers, modules, backends, data sources and provisioners are rejected by this
validator. Terraform formatting is a diagnostic only: global reformatting would
violate protected-byte requirements, so the pipeline never silently reformats
source to improve a score.

```bash
python scripts/prepare_public_benchmarks.py \
  --datasets terraform \
  --cache /absolute/path/to/public-data-cache \
  --out /absolute/path/to/terraform-controls \
  --terraform-executable /absolute/path/to/verified/terraform
```

The recorded result is 2/2 reference edits satisfying the requested input change,
protected parsed configuration invariants, and real Terraform validation; 0/2
unchanged inputs satisfy the requested change. These are oracle controls, not
LLM results. Passing finite configuration checks is `TESTED`, not a proof of cloud
runtime behavior. [Terraform's own documentation](https://developer.hashicorp.com/terraform/cli/commands/validate)
limits validation to syntax/internal consistency rather than remote service state.

For Spider-derived edits, `--spider-db-root` enables read-only SQLite controls.
The gold and unchanged queries must both execute and produce distinguishable
observations before an input can become evaluation-ready. The current comparison
is output column names plus an unordered row multiset on a concrete database;
it is finite `TESTED` evidence, not universal SQL equivalence or an official
[Spider test-suite score](https://github.com/taoyds/test-suite-sql-eval).
Queries without an unquoted integer comparison are excluded by the deterministic
derivation. Threshold edits which do not change observed rows remain recorded as
undistinguished, not scored as valid tasks. No model outputs have selected these
cases.

## Remaining execution gates

The official CodeEditorBench Docker/HUSTOJ evaluator and official SWE-bench Lite
Docker harness have not been executed for V2. A conventional stdout check is not
a faithful substitute for either benchmark. Spider's official database archive
is separately distributed; query parquet files alone are not executable database
fixtures. Reference controls, unchanged controls, timeouts, model context fit,
license notices, baseline fidelity and independent review must all be recorded
before a final protocol is frozen. A 500-task target is a compute and coverage
proposal, not evidence that 500 independent supported tasks have been completed.

The optional `--validate-canitedit --oracle-python /absolute/path/to/cpu/python`
executes all original gold and unchanged program controls in the existing isolated
worker. It records every failure and timeout, uses only the functional-test endpoint,
and leaves preservation `UNKNOWN`. It does not reuse V1 AST-proxy joint success as
a V2 semantic certificate. The raw control file and environment are kept separately
from the source-compatibility inventory.

The retained CanItEdit development preflight executed 210 controls: 104/105
reference programs passed the original functional tests and 0/105 unchanged
programs passed. Task 78 required unavailable `vllm`; three unchanged-program
timeouts were retained. Dependency-analysis source changed during that run, so
the combined inventory guard rejected its preparation manifest. The raw controls
remain labeled provisional under `data/v2_public/development_preflight/`; they
are not substituted for a frozen V2 evaluation. A subsequent source-only inventory
completed with stable recorded source hashes.
