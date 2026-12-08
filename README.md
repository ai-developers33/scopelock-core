# ScopeLock V2

ScopeLock is a training-free research prototype for editing a declared region of a Python, SQL or infrastructure artifact. V2 adds finite repair alternatives, independently checked region certificates, explicit observation contracts and actual token-level grammar masks.

**Status: development implementation, not an EAAI-ready experimental result.** The full public-benchmark campaign, published-method live comparisons, live ablations and independent external replication are incomplete. The proposed 500 × 3 × 9 evaluations have not been performed. Results from the legacy V1 notebook must not be presented as V2 results.

The [V2.1 independent review and Colab development notebook](experimental/v21_review/README.md) cover the December 8 upload, its scoped repairs, public oracle controls, and the matched decoding diagnostic. The recorded CPU checks and public task inventory can be reproduced independently.

## Reviewed likelihood-localization experiment

The separately uploaded MAP notebook has been audited and repaired in
[experimental/map_pilot](experimental/map_pilot/README.md). Concrete
counterexamples refute its unrestricted copying certificate and global MAP
claim; the original notebook is preserved. The revised implementation uses an
explicit likelihood heuristic, exact AST assembly, real JSON-schema token
masking, fail-closed static checks, and complete experiment provenance.

The [reviewed Colab notebook](notebooks/ScopeLock_MAP_Reviewed_Pilot_Colab_T4.ipynb)
contains a six-input, one-model, four-method development generation pilot.
It contains no completed new GPU results and never executes generated Python.
Functional correctness remains unmeasured until isolated official benchmark
evaluation. This experimental fork does not replace the V2 certificate pipeline
or satisfy the final research acceptance criteria. Its
[separate-agent review](experimental/map_pilot/review/independent_review.md)
states the precise remaining limitations.

## Implemented guarantees and limits

| Component | Implemented evidence | Boundary |
|---|---|---|
| Typed dependency model | Edge types, provenance, activation conditions, iterative cycles/SCCs, explicit unknowns | Restricted static fragments; unresolved effects abstain by default |
| Mandatory closure | Worklist fixed point and checkable witness paths | Least region for the declared mandatory model |
| Alternative repair optimization | Five integer-weight objectives, exact small-model enumeration, deterministic ties | Up to 20 units by default; larger solver witnesses are `FEASIBLE`, not certified optimal |
| Preservation | Exact span reconstruction, static interfaces, bounded pure-Python SMT, finite Python/SQLite/HCL observations | `PROVED`, `TESTED`, `UNKNOWN`, `VIOLATED` remain distinct |
| Constrained decoding | XGrammar-based Hugging Face logits masking, accepting termination, strict assembly | Restricted grammars, batch one, no beam/speculative generation or cross-hole KV reuse |
| Proof-carrying pipeline | Optimization → bounded retries → checks → independent certificate verification | Optional frozen finite-catalog expansions are independently replayed; arbitrary expansions abstain |
| Adaptive framework | Candidate retries, repeated-candidate detection and finite-catalog necessity checks | Catalog exhaustiveness is a declared restriction, not universal repair necessity |

A certificate is relative to an externally supplied specification. It cannot select its own protected contracts or declare itself authoritative. Permission alternatives do not prove that an adapter was implemented correctly; its named realization contracts must also pass. Frozen source bytes alone do not prove preserved runtime behavior.

See [formal model](docs/formal_model.md), [proofs](docs/proofs.md), [refinement replay](docs/refinement_replay.md), [verification](docs/verification.md), [decoder](docs/constrained_decoding.md), and [independent review](docs/independent_review.md). The review is a separate agent audit, not external human replication.

## Install and test

Use Linux with Python 3.12 or newer. Executable candidates run through bubblewrap and a socket-denying seccomp filter; the harness fails closed if this isolation is unavailable.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[verification,decoder,data,test]'
# Install bubblewrap and libseccomp2 using the host package manager.
python -m unittest discover -s tests -v
```

`configs/oracle-requirements.lock` pins direct CPU oracle dependencies. GPU generation uses a separate environment with CUDA PyTorch and `configs/gpu-requirements.lock` plus `configs/decoder-requirements.lock`. Every live run records both environments. Direct pins are not a substitute for the saved full `pip freeze`.

The optional cached tokenizer replay checks are integration tests, not model-performance experiments:

```bash
SCOPELOCK_TOKENIZER_TESTS=1 python -m unittest discover -s tests -p test_constrained_decoder.py -v
```

## Reproduce mechanism controls

```bash
python scripts/prepare_v2_engineering_cases.py
python scripts/run_v2_engineering_controls.py
python scripts/run_v2_refinement_control.py
python scripts/benchmark_v2_objectives.py
python scripts/benchmark_v2_scalability.py --repeats 3
python scripts/plot_v2_results.py
```

The three engineering controls have explicit reference edits and unchanged-input negative controls. Reference edits are never fed to the model. They demonstrate a compatible payment API change, SQL result modification with a protected CTE observation, and a literal infrastructure attribute change. They are synthetic development examples, not industrial deployments.

The separate adaptive control uses a predeclared catalog containing complete candidate programs, including a valid repair. It demonstrates replayable catalog-relative refinement, not discovery of an unknown repair by an LLM. Catalog artifacts are not included in generation prompts.

Raw control records and certificates are written under `results/v2_controls/`. Scalability measures graph extraction, mandatory closure, explicit witness size and verification on 100–10,000-line synthetic artifacts. Repeated timings are not additional independent programs.

## Independently verify a certificate

Provide the original and edited source, instruction and normative specification independently from the certificate:

```bash
python -m scopelock.verifier \
  --certificate edit-certificate.json \
  --original original.py --edited edited.py \
  --instruction instruction.txt --spec specification.json \
  --out verification.json
```

`CERTIFIED_MODEL_RELATIVE` is a proof claim only within the implemented finite model and declared supported observations. `VERIFIED_TESTED` uses finite executable evidence. `FEASIBLE_VERIFIED` does not establish optimality. `PARTIAL_UNKNOWN`, `UNBOUND_SPECIFICATION`, `REJECTED` and abstentions must remain visible.

The verifier recomputes final grammar membership; historical masking telemetry alone cannot independently prove what happened during generation.

## Public benchmarks and published baselines

See [dataset preparation](docs/datasets.md) and [published baseline adapters](docs/published_baselines.md). The pinned inventory covers CanItEdit, CodeEditorBench, SWE-bench Lite, Spider-derived SQL edits and Terraform-derived controls. An inventory row is not a successfully evaluated task.

Current dependency-fragment coverage is narrow: 7 of 105 CanItEdit programs and 223 of 1,257 Python CodeEditorBench inputs in the recorded source audit. Unknown cases and exclusions remain in the manifests. All public rows are initially `main_campaign_eligible: false`.

Official CodeEditorBench and SWE-bench evaluators have not produced ScopeLock V2 scores. Spider database controls are gated on database access. Terraform controls execute isolated `terraform validate` without deployment. Derived SQL/infrastructure tasks are labeled as derived data, not official benchmark tasks.

RepoGraph/its embedded Agentless scaffold are prepared as explicitly adapted published baselines. Fixed-response adapter tests are not live-model results. Official repository-test scoring and actual runtime model identity remain prerequisites for comparative claims. Prompt lookup is not EfficientEdit.

The [related-work matrix](docs/related_work.md) documents close optimization, counterexample-guided repair, type-constrained decoding and proof-carrying predecessors. No priority or “first method” claim is established.

## GPU evaluation and analysis

Use `notebooks/scopelock_v2_colab_t4.ipynb` for V2. The older notebook and `scopelock.experiments.live` are V1 paths. The V2 collector is `scopelock.experiments.v2_live` and must use the integrated proof-carrying pipeline.

The exact reviewed nine-attempt development pilot completed in Colab. Its
[provisional observed summary](results/v2_observed/colab_pilot_summary.json)
records joint success of 2/3 for Full-Regen, 1/3 for grammar-only localization,
and 1/3 for ScopeLock V2, which abstained twice. This is a negative development
result, not evidence of an effectiveness improvement. Complete raw export and
independent record checking are pending; the manuscript does not report
numerical V2 GPU results yet. See the current
[acceptance ledger](docs/v2_acceptance.md) and [pilot limitations](docs/v2_pilot_limits.md).

A frozen protocol must match the independently reviewed source, task contents, normative specifications, evaluators, model revisions and approved pilot scope. The main-campaign gate additionally requires public-data controls and the required audited baseline roles. Do not widen a pilot by editing its task list or budgets after approval.

```bash
python -m scopelock.experiments.protocol \
  --template configs/v2_pilot.template.json \
  --tasks data/v2_engineering/tasks.jsonl \
  --review research/independent_review.json \
  --out protocols/v2_pilot.json

python -m scopelock.experiments.statistics \
  --records merged-records.jsonl --protocol protocols/v2_pilot.json \
  --out results/v2_analysis.json
```

Statistical analysis rejects incomplete grids, mixed revisions, duplicated records and contradictory failure/success labels. It uses paired program-level comparisons, bootstrap intervals, exact McNemar tests when there is one observation per program, paired permutation tests and Holm correction across primary contrasts. Small template-controlled pilots do not establish generalization or speedup.

## Provenance, citation and licensing

`CITATION.cff` identifies this development software. `research/references.bib` records the inspected related work. A manuscript draft is not a peer-reviewed publication.

ScopeLock code uses the [MIT License](LICENSE); see `NOTICE` for third-party scope. Dataset and upstream implementation licenses remain separate. Keep their notices and usage restrictions, including CanItEdit's no-training terms. No employer code or private engineering data is included.
