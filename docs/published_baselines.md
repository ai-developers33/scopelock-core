# Published baseline adapter status

The repository contains an executable **adapter validation scaffold**, not a
reproduction of published benchmark results. Live published-baseline execution
is deliberately disabled. `--dry-run` emits a command plan; `--fixture` runs
fixed responses on one exact, built-in addition example without loading an LLM.
Neither is evidence of model accuracy or SWE-bench success.

## Pinned upstream and comparison arms

The adapter uses the official
[RepoGraph repository](https://github.com/ozyyshr/RepoGraph) at commit
`6c3977d87845993bf2c0359b4ac752278d7f3c45`. The root license is Apache-2.0;
upstream source stays in a separate checkout with its original notices.

| Arm | Implemented behavior | Permitted description |
|---|---|---|
| `repograph_local` | Released graph construction/retrieval, localization, repair parsing and reranking scaffold, with the local-transport adaptation described below | RepoGraph scaffold, local-model adaptation; not original-paper reproduction |
| `agentless_host_local` | The same embedded host with `--repo_graph` omitted | RepoGraph's embedded Agentless host, graph disabled; not current Agentless v1.5 |

No CodePlan, SynFix, EfficientEdit, or other published method is simulated under
its published name. Those methods must be implemented and validated separately
or omitted from direct performance claims. The two arms above have not completed
live model evaluation or official SWE-bench scoring.

## Changes to the upstream code

`scripts/prepare_published_baselines.py` verifies audited source-file hashes and
writes the complete `adaptation.patch`, original and adapted file hashes, pinned
commit, configuration hash, and adapter hash to the external work directory.
It refuses a changed or unrecognized checkout.

The patch removes an unconditional skip of the first 55 dataset rows, substitutes
the declared local model and context budget for the hardcoded GPT-4o settings,
and installs bounded loopback transport with explicit token accounting. It fixes
stale `RepoMap`/`CodeGraph` entrypoints and released namedtuple/dictionary tag
mismatches. The runner normalizes repository-relative paths, graph file formats,
and definition/reference line-number representations. It retains the upstream
prompts, graph retrieval, patch parsing, normalization, and majority voting.
These repairs and the model substitution are adaptations, not evidence that the
original paper's experiment has been reproduced.

The released reranker uses hardcoded `plausible=True` values. The adapter omits
`--plausible`; a produced patch is **GENERATED_NOT_EVALUATED**, never a successful
repair. All results record `official_evaluation: NOT_RUN`.

## Why live execution is gated

An endpoint returning the requested model name and matching prompt token counts
does not establish which weight revision, quantization, or tokenizer it loaded.
The existing transport interface has no trustworthy runtime identity mechanism.
Requested model metadata therefore remains `REQUESTED_NOT_OBSERVED` in dry-run
plans. It must not be described as verified model provenance.

Upstream `CodeGraph` executes source import statements while discovering external
functions. A normal subprocess with a timeout is not a sandbox. The current
fixture path permits only the exact built-in source bytes and rejects other
repositories, symlinks, modified files, and unexpected untracked files. No public
repository is executed through this path. A reviewed isolation mechanism is
required before real repository extraction can be enabled.

`validate_execution_mode` fails before live transport or worker execution.
Changing the configuration does not enable live inference. The remaining gates
are concrete: observed serving identity and environment records, repository
execution isolation, a frozen and independently reviewed pilot protocol with
matched budgets, and the pinned official SWE-bench evaluation harness. Main
campaign execution remains unsupported.

## Reproduce the adapter checks

Use a fresh directory outside the ScopeLock checkout. This setup downloads the
pinned upstream source and installs the pinned direct dependencies into its own
environment. The generated `environment.lock` records resolved packages.

```bash
python3 scripts/prepare_published_baselines.py \
  --work-dir /tmp/scopelock-published-adapter --install
python3 -m unittest tests.test_published_baseline_adapter -v
python3 scripts/run_published_baseline.py \
  --work-dir /tmp/scopelock-published-adapter \
  --output /tmp/scopelock-published-fixture-records --fixture
SCOPELOCK_PUBLISHED_WORK=/tmp/scopelock-published-adapter \
  python3 -m unittest tests.test_published_baseline_adapter -v
```

The optional integration test runs both graph-on and graph-off pipelines on one
addition fixture, checks that each selected patch applies, and checks all 13
fixed-response requests per arm: three localization requests and ten repair
candidates. These 26 HTTP responses are deterministic adapter tests, not 26 LLM
evaluations or independent benchmark tasks. Fixture token counts are explicitly
artificial and must not appear in efficiency comparisons.

Raw fixture artifacts include task and source provenance, the complete patch,
environment lock, commands and process logs, per-request traces, all candidate
patches, selected prediction, and terminal records. Failed stages remain in
`run_records.jsonl`. Output directories are immutable; choose a new directory for
each run. The generated code is not evaluated by the official SWE-bench Docker
harness, and no official success rate is reported.
