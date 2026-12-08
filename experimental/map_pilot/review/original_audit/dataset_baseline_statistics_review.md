# ScopeLock-MAP notebook: dataset, baseline, evaluation, and statistics audit

Artifact reviewed: notebook SHA-256 `d37b95aa35f2b069e43024bc2087317086da7b42db18899793bb2954dccc4a57`, extracted source in this directory. The uploaded notebook and Git repositories were not edited. No model inference and no public, generated, or reference program execution was performed. The diagnostic script reads official dataset JSON, parses its ASTs, and invokes only the audited pure metric/statistics functions.

**Decision: do not use this notebook's current outputs as a final comparative experiment.** Public dataset selection is useful, and no gold answer is passed directly through the displayed generation call. However, evaluation isolation, reproducibility, failure accounting, baseline labeling, and the statistical estimand need corrections before a frozen pilot.

## Severity-ranked findings

### P0 — Generated Python executes with the notebook user's filesystem and network access

- `source/scopelock_map/real_benchmarks.py:116–136` concatenates model output and tests, then runs the system Python with inherited environment and working directory. A five-second timeout and a temporary filename are not an execution sandbox.
- `cell_01.py:35–40` mounts Google Drive before this execution. Candidate code can therefore access the mounted account files and runtime resources. Descendant processes are not explicitly terminated as a process group; memory, output, and filesystem writes are not bounded.
- `real_benchmarks.py:124–125` equates exit code zero with tests having passed. A candidate that exits successfully before the appended tests are reached is classified PASS. This follows directly from control flow; no such candidate was executed in this audit.
- Required repair: separate generation from a disposable, credential-free, network-disabled evaluator with explicit resource limits; use the benchmark's trusted evaluation driver and an unambiguous test-completion result. Mount persistent storage only in the trusted coordinator, outside the candidate sandbox.

### P1 — Resume can silently mix incompatible experiments, and raw generations are not retained

- `cell_06.py:52–60,68–74` resumes solely by `(model_id, task_id, method)`. Changing lambda, implementation, dataset/test contents, model/tokenizer commit, quantization, prompt, or package version neither invalidates nor distinguishes existing rows.
- `cell_06.py:106–128` saves scalar counts and metrics but drops `edited_source`, prompts, raw completions/token IDs, compiler diagnostics, source identity, actual model/tokenizer revision, dataset/test hashes, and per-stage termination reasons. Re-evaluation and independent checking are impossible from that JSONL alone.
- `cell_07.py:20–28` uses an even weaker `(task_id, lambda)` resume key for the sweep, with no model or code identity.
- Required repair: a content-addressed frozen protocol/run ID bound to code, all data and oracle bytes, model/tokenizer commits, environment, and method parameters; reject mismatches and duplicates; preserve every raw attempt and artifact.

### P1 — Missing attempts are omitted, and the analysis accepts incomplete or duplicate grids

- `cell_06.py:88–128` has no per-attempt exception handler around generation/partition/metric computation. OOM, context errors, parser errors, or interruption terminate the loop before a record is written. A timeout in the test helper becomes a generic failed outcome, while infrastructure errors are not separately classified.
- `real_benchmarks.py:264–266` overwrites duplicate keys; `:318–324` compares only the intersection of available records. Method means at `:286–315` can use different denominators from those paired tests. No planned-grid completeness check precedes the LaTeX export in `cell_08.py`.
- Safe diagnostic: a duplicate baseline result was silently replaced and an unmatched baseline row still entered its marginal mean; no error was raised. See `audit_dataset_stats.json`.
- Required repair: one terminal record for every registered task/model/method/seed, including failure/timeout/abstention, immutable attempts, explicit retry identity, and analysis that rejects duplicates or incomplete grids rather than dropping them.

### P1 — 374 instruction views are not 374 independent programs; current intervals and tests ignore that dependence

- `real_benchmarks.py:174–215` creates descriptive and lazy views of each CanItEdit row, using identical before/gold/tests. `cell_06.py:12–14` calls the resulting combined set 374 tasks without distinguishing views and program groups.
- Official current data inspection found **105 CanItEdit rows, 210 instruction views, and 104 distinct normalized original programs**: row IDs 36 and 40 share the same original text. HumanEvalFix-Python contributes 164 distinct originals. The combined set therefore has **374 instruction views, 269 benchmark rows, and 268 distinct normalized original texts**. Those text counts are an audit observation, not a claim that text identity is a complete dependence model.
- `real_benchmarks.py:275–284` bootstraps individual rows; `:320–324` applies ordinary McNemar to the overall paired views. Descriptive/lazy views and same-input rows are correlated, so the aggregate independence assumption is not justified. Overall averaging also gives CanItEdit two views per program while HumanEvalFix has one.
- The scalar McNemar binomial calculation and within-call Holm implementation are mathematically recognizable; the problem is the sampling unit and analysis family. `cell_08.py:5–20` separately repeats overall, dataset, and model analyses without declaring one primary family; no paired difference CI or effect-size uncertainty is returned. Despite its docstring, the code does not run a Wilcoxon latency test.
- Required repair: explicit benchmark-row and original-program group IDs, reported view/row/program counts, program-clustered paired resampling/permutation for combined analyses, separate per-view results, preregistered weighting and comparison families, and paired effect sizes with CIs.

### P1 — The claimed “exact EMNLP 2026” metric is a different metric, and invalid outputs can receive zero unit drift

- `real_benchmarks.py:43–48,77–85` tokenizes the entire file with a regex, normalizes both distances by input length, and clamps negative excess to zero. The cited paper instead describes extracted function bodies with comments/formatting removed, normalization by the larger token count of each compared pair, and signed `D_model - D_gold`; its default edit-fidelity analysis uses passing repairs (paper section 3.1 and page 4, detailed below).
- `real_benchmarks.py:89–105` parses the candidate before counting gold-untouched units. If candidate parsing raises, the denominator remains zero and unit mutation rate is reported as **0.0**, a best-looking score. Safe diagnostic: `def broken(:` received `gold_untouched_units=0` and `unnecessary_unit_mutation_rate=0` despite a known untouched second function.
- `real_benchmarks.py:288–290` averages fidelity over failed and passing attempts. An unchanged but incorrect candidate also has clamped excess zero. Thus failure/under-editing can improve the reported edit-fidelity average.
- Gold-untouched unit equality is a structural proxy, not collateral behavioral drift. A reference edit is not automatically the unique or globally smallest semantic fix, especially for open-ended CanItEdit feature changes.
- Required repair: reproduce the exact cited implementation and protocol, or rename and define the modified metric; classify invalid/undefined metrics explicitly; preserve success denominators, and report joint success/preservation plus clearly labeled successful-only fidelity analyses.

### P1 — “Published baselines” are mostly local adaptations, and XGrammar enforces only backticks

- `decoding_methods.py:42–68` is a handwritten search/replace parser, not upstream Aider or SWE-agent. It accepts a partially applied set of blocks whenever any block matched (`:68`), suppressing failed blocks without an explicit invalid-generation status. `:147` nevertheless calls the methods “all published baselines.”
- `decoding_methods.py:276–288` uses a new preservation clause and different system prompt from the cited paper's Appendix A.3. This is a defensible inspired baseline if labeled as such, not an exact published-method replication.
- `decoding_methods.py:163–165` compiles a grammar allowing arbitrary non-backtick text until a closing fence. It does not enforce Python syntax, indentation, calls, or SQL structure. `:166–168,302–310` silently falls back to no grammar processor on initialization errors, but the arm still retains its `XGrammar_Constrained` name. The scalar `xgrammar_active` is a useful flag, but summaries do not gate on it.
- Required repair: label “Aider-format-inspired local parser” and “preservation-prompt adaptation,” or pin/run upstream implementations faithfully; reject partial failed patches; use an actual language grammar and fail closed when a constrained arm cannot initialize. Report library use separately from novel method claims.

### P1 — Static-analysis failure is indistinguishable from a clean program

- `compiler_oracle.py:63–90` returns an empty diagnostic list when Pyright is missing, times out, fails, or returns unrecognized output. `cell_03.py:19–20` prints a known-bad sample's diagnostics but does not assert that the expected error was detected.
- `decoding_methods.py:465–486` and `cell_06.py:122` then record zero introduced compiler errors without a tool-success status. This can produce false evidence that compiler feedback worked and code was clean.
- Required repair: separate OK, DIAGNOSTICS, UNKNOWN/tool failure, and timeout; fail the verification gate on the broken-sample control; preserve raw diagnostics and environment versions. A tool error must not be interpreted as validity.

### P1 — Generation budgets differ materially among arms

- `decoding_methods.py:273,287,298,316` gives full-file arms 640 output tokens but search/replace 448. `:325–348` permits another 640-token full-file retry.
- ScopeLock gets 96–448 tokens **per active unit** (`:232–233`), optional 256-token append (`:381–391`), additional unit generations after LLR relaxation (`:409–420`), and up to two compiler-driven rounds (`:423–459`). There is no common total generation or inference-call budget per task, and no matched retry control.
- Counting one terminal workflow as an algorithmic pass@1 is possible if defined explicitly, but the reported comparison does not isolate localization/relaxation from extra generation opportunity.
- Required repair: freeze both resource-matched and native-budget protocols, log every call/prefill/token count, add matched retry controls, and include resource usage in the accuracy tradeoff. The reported total latency is only a sum of selected model/compiler timers (`:486`), excluding prompt tokenization, assembly and test execution; do not call it full end-to-end latency.

### P2 — Data/model/environment provenance is mutable, and CanItEdit's declared license is wrong

- `real_benchmarks.py:147–163` loads mutable default HF revisions and mutable conversion branches, with silent fallback between them. Hashes at `:197,212,253` cover only `before + instruction`, excluding gold/tests, source revision and metadata. `cell_04.py:16–18` hashes those incomplete row identities.
- `cell_05.py:15,26–31` loads model/tokenizer without immutable revisions and enables remote code. `cell_01.py:9–18` uses lower-bound dependency ranges and unpinned XGrammar. The notebook does not save a resolved lock file or hardware/software manifest.
- `real_benchmarks.py:191,206` says CanItEdit is CC-BY-4.0; the official current HF dataset card identifies **MIT**. HumanEvalPack is also MIT. Correct licenses must be tied to pinned data snapshots, not assumed from memory.
- Required repair: pin exact dataset/model/tokenizer commits, record source URLs, content hashes including oracle and gold, retrieval route, license notices and task exclusions; freeze actual environment dependencies.

### P2 — Development/test separation and official-protocol equivalence are not established

- Both loaders use the public `test` split (`real_benchmarks.py:176,220–225`). `cell_05.py:45–56` inspects a benchmark example; `cell_07.py:8–12` sweeps lambda on the first 40 multi-unit descriptive examples from the same set used for main evaluation. A prespecified descriptive sensitivity study is valid, but choosing lambda or fixing method behavior on these outcomes contaminates a later “final test” claim unless development groups are excluded or results labeled exploratory.
- `cell_06.py:38–47` selects the first N rows in each benchmark, not a randomized stratified sample, although the comment calls it a stratified pilot.
- The code reuses official test text but uses a custom five-second runner with the notebook's model environment. No reference-solution/unchanged-source controls verify oracle health or benchmark dependencies before inference. This is not established equivalent to the official evaluation harness. HumanEvalFix has distinct docs/tests variants; the current loader uses an instruction/docstring-derived variant and should identify it.
- All default backbone models are Qwen2.5-Coder sizes (`cell_06.py:19–35`); independent-family generalization is not tested unless the optional DeepSeek arm is actually executed.

## Positive checks and non-findings

- The actual generation call at `cell_06.py:89–95` receives only before code, instruction, domain, method and lambda. Gold and tests are used afterward at `:96–104`; no direct answer leakage into that prompt path was found.
- The official HumanEvalPack Python test strings already include `check(entry_point)`. All 164 rows were inspected by AST only. CanItEdit's tests largely use `if True:` blocks and direct asserts. **There is no missing test-function invocation finding.**
- CanItEdit and HumanEvalPack are real public datasets. The problem is independence/protocol/provenance, not fabricated dataset names.
- The EMNLP 2026 paper is real and appears in ACL Anthology. The concern is exact reproduction of its metrics/prompts, not a nonexistent citation.
- Current unit tests check several useful mechanisms, but the six-test suite does not establish oracle controls, complete evidence capture, dataset independence, valid comparative statistics, or an independent review gate.

## Official sources checked

- CanItEdit official repository: https://github.com/nuprl/CanItEdit — describes 105 programs with descriptive and lazy instructions.
- CanItEdit dataset card: https://huggingface.co/datasets/nuprl/CanItEdit — 105 rows, MIT license. Web refs `turn408625996view1`, `turn389391934view0`.
- HumanEvalPack dataset card: https://huggingface.co/datasets/bigcode/humanevalpack — Python 164 rows, MIT. Web ref `turn408625996view0`.
- OctoPack official evaluation instructions: https://github.com/bigcode-project/octopack — separate docs/test HumanEvalFix variants and official bigcode-evaluation-harness. Web ref `turn389391934view2`.
- Zhu, Hern and Kan, “When Models Edit Too Much: On the Fidelity of Minimal Code Edits,” EMNLP 2026: https://aclanthology.org/2026.emnlp-main.2092/ and https://aclanthology.org/2026.emnlp-main.2092.pdf — section 3.1, pages 3–4 and Appendix A.3. Web refs `turn408625996view2`, `turn688793451view2`, `turn925581013view2`.
- Aider official edit formats: https://aider.chat/docs/more/edit-formats.html — supports search/replace format; using that syntax alone does not reproduce the complete upstream tool. Web ref `turn925581013view0`.

Saved official dataset responses and SHA-256 values are in `official_sources/` and `audit_dataset_stats.json`. The independent pure-function diagnostics are in `audit_dataset_stats.py`. These diagnostics are audit counterexamples, not performance experiments.
