# ScopeLock V2: technical prior-art audit

Review date: 7 December 2026. This targeted review uses original papers, publisher records and official artifacts. It is not an exhaustive systematic review. The matrix describes inspected prior art; it does not assert that the evolving ScopeLock V2 implementation already meets the proposed specification. No V1 GPU pilot is treated as V2 evidence.

## Main finding

The proposed integration has a potentially defensible research question, but its individual building blocks are established. CodePlan and SynFix already adapt edits to dependencies; MaxSAT localization plus LLM counterexample loops appears in LLM-CEGIS-Repair and MENTOR; DirectFix optimizes repair structure; Monitor-Guided Decoding, Type-Constrained Code Generation and ChopChop constrain tokens using semantic information; PC³ already proposes independently checked LLM safety proofs. Any novelty claim must identify what the combined permission model and certificate establish that these methods do not report.

**Publication-status correction:** Copy-as-Decode is a withdrawn preprint in the current arXiv record. ARISE is a preprint in the inspected records. Neither should be called a peer-reviewed publication.

## Capability matrix

Y = explicitly described; P = partial or related capability; NR = not reported in inspected material, not a universal absence claim; U = insufficient access. Column definitions and source records are in `research/related_work.json`. Each row links to its publication record.

### Localization and permission selection

| Method | Locate | Dependencies | Alternative repairs | Minimum region | Minimality certificate | Feedback/refinement |
|---|---|---|---|---|---|---|
| [codeplan](https://www.microsoft.com/en-us/research/publication/codeplan-repository-level-coding-using-llms-and-planning-2/) | P | Y | NR | NR | NR | P |
| [synfix](https://aclanthology.org/2025.findings-acl.252/) | Y | Y | NR | NR | NR | P |
| [types](https://pldi25.sigplan.org/details/pldi-2025-papers/25/Type-Constrained-Code-Generation-with-Language-Models) | NR | P | NR | NR | NR | NR |
| [chopchop](https://popl26.sigplan.org/details/POPL-2026-popl-research-papers/68/ChopChop-A-Programmable-Framework-for-Semantically-Constraining-the-Output-of-Langua) | NR | P | NR | NR | NR | NR |
| [efficientedit](https://conf.researchr.org/details/ase-2025/ase-2025-papers/96/EfficientEdit-Accelerating-Code-Editing-via-Edit-Oriented-Speculative-Decoding) | P | NR | NR | NR | NR | NR |
| [decomo](https://www.sciencedirect.com/science/article/pii/S0952197626021044) | P | U | U | NR | U | U |
| [copy_as_decode](https://arxiv.org/abs/2604.18170) | P | NR | NR | NR | NR | NR |
| [prepair](https://aclanthology.org/2026.acl-long.1343/) | P | NR | NR | NR | NR | NR |
| [arise](https://arxiv.org/abs/2605.03117) | Y | Y | NR | NR | NR | P |
| [mentor](https://www.sciencedirect.com/science/article/pii/S0164121225003590) | Y | P | P | P | NR | P |
| [llm_cegis](https://ojs.aaai.org/index.php/AAAI/article/view/32046) | Y | P | P | P | NR | P |
| [directfix](https://discovery.ucl.ac.uk/id/eprint/10184116/) | Y | P | P | P | NR | NR |
| [pc3](https://ieeexplore.ieee.org/abstract/document/10765100) | NR | P | NR | NR | NR | P |
| [mgd](https://proceedings.neurips.cc/paper_files/paper/2023/hash/662b1774ba8845fc1fa3d1fc0177ceeb-Abstract-Conference.html) | NR | Y | NR | NR | NR | NR |
| [repograph](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html) | Y | Y | NR | NR | NR | P |
| [agentless](https://conf.researchr.org/details/fse-2025/fse-2025-research-papers/85/Demystifying-LLM-based-Software-Engineering-Agents) | Y | P | NR | NR | NR | P |

### Generation and preservation

| Method | Token constraints | Structural preservation | Semantic non-interference | Independent verifier | Cross-domain |
|---|---|---|---|---|---|
| [codeplan](https://www.microsoft.com/en-us/research/publication/codeplan-repository-level-coding-using-llms-and-planning-2/) | NR | P | NR | NR | P |
| [synfix](https://aclanthology.org/2025.findings-acl.252/) | NR | P | NR | NR | NR |
| [types](https://pldi25.sigplan.org/details/pldi-2025-papers/25/Type-Constrained-Code-Generation-with-Language-Models) | Y | NR | P | NR | NR |
| [chopchop](https://popl26.sigplan.org/details/POPL-2026-popl-research-papers/68/ChopChop-A-Programmable-Framework-for-Semantically-Constraining-the-Output-of-Langua) | Y | NR | P | NR | P |
| [efficientedit](https://conf.researchr.org/details/ase-2025/ase-2025-papers/96/EfficientEdit-Accelerating-Code-Editing-via-Edit-Oriented-Speculative-Decoding) | NR | P | NR | NR | NR |
| [decomo](https://www.sciencedirect.com/science/article/pii/S0952197626021044) | U | P | U | U | U |
| [copy_as_decode](https://arxiv.org/abs/2604.18170) | P | P | NR | NR | P |
| [prepair](https://aclanthology.org/2026.acl-long.1343/) | NR | P | NR | NR | P |
| [arise](https://arxiv.org/abs/2605.03117) | NR | NR | NR | NR | NR |
| [mentor](https://www.sciencedirect.com/science/article/pii/S0164121225003590) | NR | P | NR | NR | NR |
| [llm_cegis](https://ojs.aaai.org/index.php/AAAI/article/view/32046) | NR | P | NR | NR | NR |
| [directfix](https://discovery.ucl.ac.uk/id/eprint/10184116/) | NR | P | NR | NR | NR |
| [pc3](https://ieeexplore.ieee.org/abstract/document/10765100) | NR | NR | P | Y | NR |
| [mgd](https://proceedings.neurips.cc/paper_files/paper/2023/hash/662b1774ba8845fc1fa3d1fc0177ceeb-Abstract-Conference.html) | Y | NR | P | NR | P |
| [repograph](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html) | NR | NR | NR | NR | P |
| [agentless](https://conf.researchr.org/details/fse-2025/fse-2025-research-papers/85/Demystifying-LLM-based-Software-Engineering-Agents) | NR | P | NR | NR | NR |

A P in semantic non-interference can mean a type/safety property or reference equivalence on a supported fragment. It does **not** imply the system proves arbitrary protected-component behavior unchanged. A P in refinement may mean candidate feedback or impact propagation, rather than a proof that permissions must expand.

## Evidence and exact distinctions

### CodePlan: Repository-Level Coding using LLMs and Planning

**Status:** Proceedings of the ACM on Software Engineering, FSE (2024); peer reviewed. [Publication](https://www.microsoft.com/en-us/research/publication/codeplan-repository-level-coding-using-llms-and-planning-2/). [Paper](https://arxiv.org/pdf/2309.12499).

Incremental dependency analysis, change-impact rules and a plan of dependent edits coordinate repository changes. Body changes use escape analysis; signature changes affect callers and overrides. Validation can generate further obligations.

Adaptive dependency propagation is already established. A new claim needs an explicit permission-cost optimization and independently rechecked evidence, beyond may-impact planning.

**Artifact:** [https://github.com/microsoft/CodePlan](https://github.com/microsoft/CodePlan). Audited revision `e83f560a1e67c67f621fac9918f02f7016a49cbe`.
Official snapshot contains source/target/predicted repositories and metric scripts; no generation or planner implementation was present outside data. Recomputing their published metrics is not rerunning CodePlan.
Inspected evidence: Sections 2.2-2.3; Algorithm 1; change-impact Table 1; Official publication record; repository README and recursive file inventory.

### SynFix: Dependency-Aware Program Repair via RelationGraph Analysis

**Status:** Findings of ACL 2025 (2025); peer reviewed. [Publication](https://aclanthology.org/2025.findings-acl.252/). [Paper](https://aclanthology.org/2025.findings-acl.252.pdf).

RelationGraph localization is followed by consistency checks and synchronized changes to neighboring components. Regression tests validate patches; the paper describes iterative propagation.

Neighbor consistency and repair feedback do not establish universally necessary edit permissions or globally optimal semantic edits. Distinguish candidate rejection from a proven scope obligation.

**Artifact:** [https://github.com/Daniel4SE/SynFixCode](https://github.com/Daniel4SE/SynFixCode).
The paper-linked GitHub repository returned 404 through the connected GitHub API on the review date. Its public availability and license could not be verified.
Inspected evidence: Sections 2.1-2.4; Algorithm 1; Publisher metadata and paper-linked repository.

### Type-Constrained Code Generation with Language Models

**Status:** Proceedings of the ACM on Programming Languages, PLDI (2025); peer reviewed. [Publication](https://pldi25.sigplan.org/details/pldi-2025-papers/25/Type-Constrained-Code-Generation-with-Language-Models). [Paper](https://arxiv.org/pdf/2504.09246).

Prefix automata track typing context; type-inhabitation search constrains valid continuations. The formal core is a simply typed language, with a practical TypeScript subset.

Type-aware token masks are prior art. ScopeLock would need to derive masks from separately certified edit permissions and retain post-generation obligations for properties masks cannot decide.

**Artifact:** [https://github.com/eth-sri/type-constrained-code-generation](https://github.com/eth-sri/type-constrained-code-generation). Audited revision `3486122b3e980006d0f848cde1ea3d424e19dd42`.
Implementation supports TypeScript, not arbitrary Python/SQL/HCL. Full reported experiment setup specifies 80 GB GPUs; a new T4 port would be an explicitly documented adaptation.
Inspected evidence: Sections 2-4; prefix property; typing environment; Official artifact README.

### ChopChop: A Programmable Framework for Semantically Constraining the Output of Language Models

**Status:** Proceedings of the ACM on Programming Languages, POPL (2026); peer reviewed. [Publication](https://popl26.sigplan.org/details/POPL-2026-popl-research-papers/68/ChopChop-A-Programmable-Framework-for-Semantically-Constraining-the-Output-of-Langua). [Paper](https://arxiv.org/pdf/2509.00360).

Coinductive program spaces and semantic pruners reduce prefix completion to realizability. Demonstrations include reference-program equivalence modulo rewriting and a TypeScript type system.

Constrained semantic equivalence and soundness theorems already exist. Protected-observation verification must be relational and fragment-specific; it cannot be presented as the first semantic constrained decoder.

**Artifact:** [https://github.com/large-loris-models/chopchop](https://github.com/large-loris-models/chopchop). Audited revision `681083a6fd921ac9cbaf984db628cf92eb019a3f`.
Python 3.12+ framework with e-graph and TypeScript case studies. Reuse must credit its MIT implementation and retain each semantic pruner's assumptions.
Inspected evidence: Sections 3-5; Theorems 3.1-3.4; Appendix A.1; Official README.

### EfficientEdit: Accelerating Code Editing via Edit-Oriented Speculative Decoding

**Status:** ASE 2025, Research Papers (2025); peer reviewed. [Publication](https://conf.researchr.org/details/ase-2025/ase-2025-papers/96/EfficientEdit-Accelerating-Code-Editing-via-Edit-Oriented-Speculative-Decoding). [Paper](https://arxiv.org/pdf/2506.02780).

Alternates original-code reuse with draft-model generation and entropy-aware target verification. Edit-focused loss trains the draft model; acceptance need not match greedy target decoding.

Source reuse and localized generation are prior art. Speculative acceptance is not a grammar mask, protected-span proof, or semantic-preservation certificate.

**Artifact:** [https://github.com/zhu-zhu-ding/EfficientEdit](https://github.com/zhu-zhu-ding/EfficientEdit). Audited revision `e25526202f1833ce80ce5ac7d0189307920b0f65`.
Official runner needs target and draft models; README links trained LoRA checkpoints. No license was returned by repository metadata. Prompt lookup alone must not be labeled EfficientEdit.
Inspected evidence: Sections III-IV; edit-oriented training; entropy-aware verification; Official conference page and artifact README.

### A perturbation-driven reinforcement learning framework for automatic program repair

**Status:** Engineering Applications of Artificial Intelligence 182, 115820 (2026); peer reviewed. [Publication](https://www.sciencedirect.com/science/article/pii/S0952197626021044).

DeCoMo trains repair as recovery from syntactic, structural and semantic perturbations, combining outcome rewards and process regularization. Publisher content reports evaluation on DebugEval and CodeEditorBench.

Its edit-size preference is learned through reinforcement learning; that differs from a checked finite-region optimum. Training-free operation is a design distinction, not proof of superior repair.

No official code repository or reproducible checkpoint was verified by targeted title/name searches. Unverified capabilities remain U, not asserted absent.
Inspected evidence: Publisher abstract, introduction, setup and conclusion excerpts; full paper unavailable in this retrieval.

### Copy-as-Decode: Grammar-Constrained Parallel Prefill for LLM Editing

**Status:** arXiv:2604.18170 (2026); withdrawn preprint. [Publication](https://arxiv.org/abs/2604.18170).

Historical abstract describes a copy/gen edit grammar, token FSM and parallel-prefill copy primitive. Its numbers concern kernel measurements and oracle-copy ceilings rather than a complete reliable editor.

The current arXiv record marks v2 withdrawn for authorship/contribution agreement issues. Retain as historical disclosure only; do not rely on its reported performance as validated comparative evidence.

Withdrawn May 24, 2026. No current official implementation verified; matrix P entries indicate described mechanisms, not an independently inspected implementation.
Inspected evidence: Current arXiv withdrawal notice and retained abstract; v1 PDF retrieval failed.

### QiMeng-PRepair: Precise Code Repair via Edit-Aware Reward Optimization

**Status:** ACL 2026, Long Papers (2026); peer reviewed. [Publication](https://aclanthology.org/2026.acl-long.1343/). [Paper](https://aclanthology.org/2026.acl-long.1343.pdf).

Self-Breaking creates buggy programs; Self-Repairing uses edit-aware GRPO. The objective rewards correct repairs with restrained edit distance, and evaluation includes Python and Verilog.

Minimal-edit motivation and joint correctness/edit-extent metrics are prior art. A learned reward is distinct from per-instance mathematical optimality; neither should be described as guaranteeing globally minimal semantic repair.

**Artifact:** [https://github.com/kcxain/QiMeng-PRepair](https://github.com/kcxain/QiMeng-PRepair). Audited revision `8a060117ee1ecc431018bb7a19af89195998d0c4`.
Official code primarily exposes training/reward machinery. Metadata did not expose an explicit license. Evaluation of released weights would require separately verified checkpoint provenance.
Inspected evidence: Introduction and method; publisher metadata; Official README and reward implementation description.

### ARISE: A Repository-level Graph Representation and Toolset for Agentic Program Repair and Fault Localization

**Status:** arXiv:2605.03117 v2 (2026); preprint. [Publication](https://arxiv.org/abs/2605.03117). [Paper](https://arxiv.org/pdf/2605.03117).

Adds statement-level definition-use edges to repository graphs and exposes backward/forward slices through an agent tool interface. The official study mounts the tools on repair-agent scaffolds.

Data-flow slicing and dependency-driven localization are established mechanisms. ScopeLock must measure certified permission selection and protected observations beyond context retrieval.

**Artifact:** [https://github.com/FARD-Lab/ARISE](https://github.com/FARD-Lab/ARISE). Audited revision `3abdc361ba2cb627b8c83c2493dafd1d7cc874dd`.
Official repository contains graph, slicing, ranking and evaluation modules. No peer-reviewed venue was verified on the current primary records.
Inspected evidence: Sections 1, 3-4; current arXiv status; Official project page and repository inventory.

### MENTOR: Fixing introductory programming assignments with formula-based fault localization and LLM-driven program repair

**Status:** Journal of Systems and Software 234, 112690 (2026); peer reviewed. [Publication](https://www.sciencedirect.com/science/article/pii/S0164121225003590). [Paper](https://pmorvalho.github.io/uploads/papers/jss26-MENTOR.pdf).

CFaults encodes failing tests and relaxed statements as MaxSAT, then LLMs fill localized sketches in a counterexample-feedback loop. Clustering and variable alignment support C teaching-program repair.

This is a close solver-plus-LLM-plus-CEGIS predecessor. A new contribution needs permission-level alternative obligations and external certificate rechecking; simply combining MaxSAT, holes and counterexamples is insufficient.

**Artifact:** [https://github.com/pmorvalho/MENTOR](https://github.com/pmorvalho/MENTOR). Audited revision `2b52192022dd462cb335363fd5b628d138ddda05`.
Official repository and Zenodo artifact are available. Its C-program/test-suite task differs from Python repository, SQL and IaC edit permissions.
Inspected evidence: Sections 3.3-3.4; Figure 4; Author PDF, publisher metadata and artifact.

### Counterexample Guided Program Repair Using Zero-Shot Learning and MaxSAT-based Fault Localization

**Status:** AAAI 2025 (2025); peer reviewed. [Publication](https://ojs.aaai.org/index.php/AAAI/article/view/32046). [Paper](https://pmorvalho.github.io/uploads/papers/aaai25-LLM-CEGIS-Repair.pdf).

Training-free LLM repair uses MaxSAT-localized program sketches and failing-test feedback. It predates the expanded MENTOR journal framework.

Training-free minimum-fault localization followed by counterexample-guided generation cannot itself be claimed novel. Separate region feasibility certificates from test-consistent repairs.

**Artifact:** [https://github.com/pmorvalho/LLM-CEGIS-Repair](https://github.com/pmorvalho/LLM-CEGIS-Repair).
Primary publisher PDF endpoint denied automated retrieval; author-hosted full paper was opened. Repository is paper-linked; revision and license were not audited here.
Inspected evidence: Abstract, preliminaries, counterexample-guided repair method; Author PDF and official archived artifact.

### DirectFix: Looking for Simple Program Repairs

**Status:** ICSE 2015 (2015); peer reviewed. [Publication](https://discovery.ucl.ac.uk/id/eprint/10184116/). [Paper](https://discovery.ucl.ac.uk/id/eprint/10184116/1/icse15.pdf).

Partial MaxSMT and component-based synthesis jointly select fault locations and simple repairs while preserving program structure. The guarantees and objectives are tied to encoded traces and tests.

Optimization for minimal repair structure is long-established. ScopeLock should optimize authorized permissions under declared repair obligations, and avoid implying this is the first solver-based minimal repair.

Official author/institution paper located; no runnable upstream implementation was verified in this audit.
Inspected evidence: Sections I-IV; repair-condition formulation.

### Vision Paper: Proof-Carrying Code Completions

**Status:** ASE Workshops 2024 (2024); peer reviewed workshop. [Publication](https://ieeexplore.ieee.org/abstract/document/10765100). [Paper](https://www.cs.ucdavis.edu/~cdstanford/doc/2024/ASEW24b.pdf).

PC3 generates Dafny code and safety proofs checked independently. Effectful APIs carry verification conditions; compiler feedback drives bounded retries. The prototype focuses on filesystem safety.

Proof-carrying LLM output and independent verification are prior art. A ScopeLock certificate must add a distinct region-optimality claim and protected-observation relation, with a clear trusted computing base.

**Artifact:** [https://github.com/DavisPL/PCCC](https://github.com/DavisPL/PCCC). Audited revision `331ebdfe173e6ea90de50fc723ef268010d113ba`.
Official README says full function-body generation is implemented and partial completions remain in progress; safety-condition conversion is currently manual.
Inspected evidence: Sections 2.1-2.6; effectful interface assumptions; Official paper and README limitations.

### Monitor-Guided Decoding of Code LMs with Static Analysis of Repository Context

**Status:** NeurIPS 2023 (2023); peer reviewed. [Publication](https://proceedings.neurips.cc/paper_files/paper/2023/hash/662b1774ba8845fc1fa3d1fc0177ceeb-Abstract-Conference.html). [Paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/662b1774ba8845fc1fa3d1fc0177ceeb-Paper-Conference.pdf).

Monitors query repository-aware static analyses and convert results to token-logit masks without retraining. Demonstrations cover identifier dereferences, argument counts and stateful API protocols.

Dependency-conditioned, training-free decoding already exists. ScopeLock must connect such constraints to checked permissions and a relational postcondition rather than present logit masking as a new technique.

**Artifact:** [https://github.com/microsoft/monitors4codegen](https://github.com/microsoft/monitors4codegen). Audited revision `1ffb737834ea27eee26c02bf9b14d0c456e27afb`.
Official artifact includes Hugging Face MGDLogitsProcessor, monitors and language-server integration. Existing language support must be checked before adapting to a new domain.
Inspected evidence: Sections 1-3; repository-context monitors; Official code README and HF processor interface.

### RepoGraph: Enhancing AI Software Engineering with Repository-level Code Graph

**Status:** ICLR 2025 (2025); peer reviewed. [Publication](https://proceedings.iclr.cc/paper_files/paper/2025/hash/4a4a3c197deac042461c677219efd36c-Abstract-Conference.html). [Paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/4a4a3c197deac042461c677219efd36c-Paper-Conference.pdf).

Repository definition/reference graphs supply navigation context to procedural and agentic repair systems. Official code integrates with Agentless and SWE-agent.

Graph-guided repository localization is established. Region authorization and machine-checked preservation are different obligations, not a substitute for a fair repair-baseline comparison.

**Artifact:** [https://github.com/ozyyshr/RepoGraph](https://github.com/ozyyshr/RepoGraph). Audited revision `6c3977d87845993bf2c0359b4ac752278d7f3c45`.
Promising published dependency-aware comparator: run the official graph plus a complete host scaffold, keeping the same host/model/budget in its no-graph control. A one-hop imitation is an approximation.
Inspected evidence: Paper methodology and integration overview; Official ICLR proceedings and repository README.

### Demystifying LLM-Based Software Engineering Agents

**Status:** Proceedings of the ACM on Software Engineering, FSE (2025); peer reviewed. [Publication](https://conf.researchr.org/details/fse-2025/fse-2025-research-papers/85/Demystifying-LLM-based-Software-Engineering-Agents). [Paper](https://lingming.cs.illinois.edu/publications/fse2025.pdf).

Hierarchical localization selects files, symbols and edit locations. Candidate patches are validated and ranked using regression and generated reproduction tests.

Localized edit generation and test-based selection are established. Equalize the complete inference budget; a single AST-hole prompt is not a faithful Agentless implementation.

**Artifact:** [https://github.com/OpenAutoCoder/Agentless](https://github.com/OpenAutoCoder/Agentless). Audited revision `5ce5888b9f149beaace393957a55ea8ee46c9f71`.
Promising published localized-edit comparator. Official reproduction uses API-backed models; local-model substitution and sample counts must be recorded as adaptations.
Inspected evidence: Sections 1-3; localization, repair and validation; Official FSE record and code README.

## Claims that the implementation must earn

| Proposed claim | Required mathematical/algorithmic distinction | Evidence needed before using it |
|---|---|---|
| Least dependency-closed region | Standard fixed-point/reachability property under a fixed active edge set. | Worklist proof and deep-chain/cycle tests; describe as a foundation, not primary novelty. |
| Minimum-cost authorized region | Choose among explicitly encoded repair alternatives and account for unit/token/byte/risk costs. | Exact finite model, deterministic ties, objective disclosure and independently replayed lower-cost exclusion. |
| Counterexample-guided permission refinement | Add a scope constraint only when the evidence justifies it independently of one bad candidate. | Counterexample taxonomy, retry-in-place path, mechanically checked expansion reasons and failed/unknown cases. |
| Semantic non-interference | Relational equivalence of declared protected observations under explicit language/effect assumptions. | Independent replay of bounded/symbolic evidence; finite tests labeled TESTED; unsupported aliasing, reflection and external effects labeled UNKNOWN. |
| Dependency-conditioned token constraints | Compile validated regional obligations into incremental admissibility predicates. | Live logit-mask traces, EOS acceptance checks, multi-character/Unicode tokenizer tests and post-verification of residual obligations. |
| Proof-carrying edits | Bind artifacts, graph, policy, optimization witness and preservation evidence to a checkable record. | A verifier recomputes trusted checks and rejects digest swaps, omitted obligations, forged optimum claims and unauthorized edits. |

The finite model is part of the trusted input. A digest binds a graph but does not prove its completeness. Exact optimality over an incomplete graph remains exact only for that incomplete graph. An adapter choice that exists in Boolean logic but cannot be implemented with the available edit grammar is not a realizable repair. Require an implementation witness and validate its contracts, or label it merely model-feasible.

An unsuccessful generation is evidence against that candidate. It is not an unsatisfiability proof for the current region. Distinguish observed counterexamples from a checked finite-model impossibility result. If the implementation cannot justify a stronger constraint, retry within the region or abstain.

## Baseline execution decision

1. **Published dependency comparator:** prioritize the official RepoGraph integration with its complete Agentless or SWE-agent host. Compare the same host with and without RepoGraph, and document the local-model adapter. Keep CodePlan and SynFix in related work; do not silently invent executable substitutes for missing upstream code.

2. **Published localized comparator:** prioritize complete Agentless localization, patch generation and selection. A one-shot diff or AST infill belongs in a separate simple-baseline row. Their results cannot be labeled Agentless.

3. **Generation control:** use the same established grammar engine with and without ScopeLock dependency constraints. This isolates ScopeLock contribution from the grammar library. Monitor-Guided Decoding and ChopChop are the relevant technical precedents; a supported-fragment study can compare their official implementations separately.

4. **Efficiency comparator:** only call a run EfficientEdit when its reuse, draft generation and entropy-aware verification are faithfully executed with documented checkpoint provenance. Downloading published trained weights does not train ScopeLock, but changes the comparator and must be disclosed. Ordinary prompt lookup is a distinct baseline.

5. **Close formal comparator:** add a bounded task set that compares region permissions against an independently encoded MaxSAT/SMT repair or localization objective. MENTOR and DirectFix motivate this control; a new Python implementation is a reimplementation or approximation, not their official execution.

All ported published baselines require a method-by-method correspondence review before the final GPU campaign. A smaller faithful comparison is scientifically stronger than assigning publication names to unrelated proxy algorithms. No numbers from these papers should be merged with newly measured ScopeLock results: models, datasets, inference budgets and hardware differ.

## Published baseline source audit: local HF/Colab feasibility

This is a read-only code audit, not an executed reproduction or a GPU measurement. A loopback OpenAI-compatible chat endpoint can serve the official scaffolds after explicit adapters. A chat endpoint alone does not reproduce their retrieval, repository preparation, test execution or candidate selection. Running the same open model through an adapted scaffold is a new controlled experiment, not reproduction of the papers' original model results.

| Official source | Pinned revision | Repository license | Current practical boundary |
|---|---|---|---|
| [Agentless](https://github.com/OpenAutoCoder/Agentless/tree/5ce5888b9f149beaace393957a55ea8ee46c9f71) | `5ce5888b9f149beaace393957a55ea8ee46c9f71` | MIT | Chat adapter is straightforward; full current recipe additionally needs embedding retrieval and Docker-backed validation. |
| [RepoGraph](https://github.com/ozyyshr/RepoGraph/tree/6c3977d87845993bf2c0359b4ac752278d7f3c45) | `6c3977d87845993bf2c0359b4ac752278d7f3c45` | Apache-2.0 at repository root | Its embedded Agentless version needs source repairs and graph-data normalization before a valid pilot. Preserve notices in reused files. |

### Agentless integration points and deviations

- [`agentless/util/model.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/util/model.py) implements `OpenAIChatDecoder` and expects chat completion choices plus usage counts. Its DeepSeek backend explicitly uses `https://api.deepseek.com`; this is not local DeepSeek-Coder inference.
- [`agentless/util/api_requests.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/util/api_requests.py) calls `openai.OpenAI(base_url=base_url)`. The [SDK source](https://github.com/openai/openai-python/blob/v1.42.0/src/openai/_client.py) supports `OPENAI_BASE_URL`. An explicit loopback base URL and a nonsecret local placeholder satisfy the SDK constructor without buying a service key. This must be wired deliberately and validated in the adapter, rather than relying on an existing remote API configuration.
- Both [`fl/localize.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/fl/localize.py) and [`repair/repair.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/repair/repair.py) restrict `--model` to named remote models and require `--backend deepseek` when the model name contains `deepseek`. Add an explicitly local backend or remove that coupling for the local endpoint; record the actual HF model and tokenizer revisions, not a GPT-4o alias.
- [`fl/FL.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/fl/FL.py) assumes `MAX_CONTEXT_LENGTH = 128000`; API token estimates use tiktoken. Substitute actual chat-template token counts and a frozen local context limit. Apply the same limit to all comparison arms, retaining overflow cases in the denominator. `--context_window=10` means ten **source lines** around a localization, not a ten-token context.
- [`fl/Index.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/fl/Index.py) uses `OpenAIEmbedding(model_name="text-embedding-3-small")` and LlamaIndex. A local chat server does not provide this model. Replacing it with a pinned local embedding model is an explicit retrieval adaptation; skipping retrieval is an ablation. Neither is exact reproduction of this part of the current recipe.
- [`test/run_tests.py`](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/test/run_tests.py) calls `docker.from_env()` and the SWE-bench harness. Regression/reproduction validation and reranking must execute for a complete current Agentless comparison. Exporting a patch without these stages produces a partial pipeline.

The [official execution recipe](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/README_swebench.md) uses Python 3.11, top three files, four edit-localization samples at temperature 0.8, and ten repairs per localization (one greedy and nine sampled). It also generates forty reproduction-test candidates and selects patches using regression/reproduction evidence. The [requirements](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/requirements.txt) are mostly unpinned and install SWE-bench from its moving Git branch; freeze resolved dependencies and the harness SHA. For a T4 pilot, `--target_id`, `--num_threads=1` and one validation worker restrict concurrency without silently discarding algorithm stages. Reducing candidate counts changes the inference budget and must be a named budget condition.

### RepoGraph integration points and reproducibility defects

- [`run_repograph_agentless.sh`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/run_repograph_agentless.sh) runs file, related-element and line localization with `--top_n=3 --compress --context_window=10 --repo_graph`; repair uses `--loc_interval --max_samples=10 --cot --diff_format --gen_and_process --repo_graph`; selection uses `--num_samples=10 --deduplicate --plausible`. Preserve these stages when naming the published comparator.
- [`agentless/fl/FL.py`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/agentless/fl/FL.py) hardcodes GPT-4o in generation calls and uses 128,000-token checks. [`repair/repair.py`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/agentless/repair/repair.py) restricts its model choice to GPT-4o. Parameterize these while preserving prompts, graph retrieval and patch parsing.
- [`agentless/util/api_requests.py`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/agentless/util/api_requests.py) creates `OpenAI()` at import. A configured loopback endpoint can redirect transport; the retry loop is unbounded and even retries invalid requests. Add finite transport retries and a task deadline, and count exhausted attempts as failed runs.
- [`agentless/fl/localize.py`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/agentless/fl/localize.py#L104-L132) **unconditionally skips the first 55 dataset rows** before applying `target_id`. Remove this resume artifact and use an explicit manifest/completed-record check. Otherwise tasks disappear without an exclusion record. The file also hardcodes `./repo_structures` and expects one JSON-array tag file plus one pickle graph per task.
- [`repograph/construct_graph.py`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/repograph/construct_graph.py#L562-L592) actually writes `graph.pkl` and append-only JSONL `tags.json`; these are not directly the names or JSON format consumed by the integration. Convert the tags to an array, write task-specific immutable files, and record the repository base commit and digests. Its older [`get_repo_structure.py`](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/agentless/get_repo_structure/get_repo_structure.py#L104-L128) references `RepoMap` despite its import being commented out. Use and test the released `CodeGraph` implementation rather than calling that stale entry point unchanged.
- The repair script sends one greedy request, then one request with `n=9` at temperature 0.8, each with `max_tokens=1024`. A local server must support this contract or serialize the nine independent samples while returning all choices and truthful token/timing totals. Serialization changes throughput; it is not KV-cache acceleration. Keep source prompt records and raw generations before patch postprocessing.

The pinned [RepoGraph requirements](https://github.com/ozyyshr/RepoGraph/blob/6c3977d87845993bf2c0359b4ac752278d7f3c45/requirements.txt) specify tree-sitter 0.21.3, tree-sitter-languages 1.10.2, grep-ast 0.3.2, networkx 3.2.1, pygments 2.18.0, OpenAI SDK 1.42.0, tiktoken 0.7.0 and LibCST 1.4.0; datasets/tqdm remain unpinned. Isolate this environment from the current Agentless and ScopeLock environments. Its embedded Agentless host is older than current Agentless: do not silently mix current retrieval/validation with the old graph integration and call the mixture the original algorithm.

### Feasible pilot boundary and required parameters

**Yes, local chat inference is technically plausible; a faithful complete T4 reproduction is not yet established.** The simplest initial controlled comparison is RepoGraph's released Agentless host with graph context enabled/disabled, using identical model transport, tasks and budgets. Call this the *official RepoGraph Agentless scaffold, locally adapted*, then separately document whether the graph-disabled host matches the version of Agentless being claimed. A standalone current Agentless arm needs its full retrieval and validation adaptation review.

For either scaffold, the loopback server must accept `model`, `messages`, `temperature`, `max_tokens`, `n` and return `choices[].message.content` plus actual `usage.prompt_tokens` and `usage.completion_tokens`. A direct HF adapter can avoid HTTP but must retain the same message semantics and sampling contract. Freeze model/tokenizer commit IDs, quantization configuration, compute dtype, chat-template digest, context cap, output cap, EOS/stop policy, generation seeds, maximum concurrent sequences and request timeout. Verify greedy and sampled calls, malformed patch handling, missing usage, overflow, server failure and every planned task ID before running final evaluation. No local endpoint, T4 memory measurement or source adaptation was executed in this literature audit.

Start with one model, one task and one active request. Check memory with the actual quantization, input length and KV cache. A quantized weight footprint alone does not establish capacity for a full 128k prompt or nine simultaneous samples. If using vLLM, select a pinned release and kernel supported by the actual GPU using its [official quantization matrix](https://docs.vllm.ai/en/stable/features/quantization/); the generic availability of an OpenAI-compatible server is not evidence that a particular Colab image/model fits.

The [official SWE-bench Docker guide](https://www.swebench.com/SWE-bench/guides/docker_setup/) requires a working Docker setup and describes at least 120 GB free disk and 16 GB or more recommended host RAM. Test those requirements on the allocated runtime before promising official success rates. A separate existing CPU Docker host can validate exported patches; until available and actually used, label them generated but **not officially evaluated**. [Colab's FAQ](https://research.google.com/colaboratory/faq.html) states that free resources and accelerator availability are not guaranteed. This audit does not establish that hosted Colab supports the required Docker execution. Do not replace the official harness with ad hoc unit tests and report an official SWE-bench score.

## Novelty wording suitable before experiments

> We study training-free code editing as a finite permission-allocation problem with alternative repair obligations. The proposed system couples exact region selection with independently rechecked certificates and explicitly scoped preservation evidence, while separating candidate failures from justified permission refinements. We evaluate whether these checks reduce unnecessary authorization and collateral changes relative to dependency-aware and localized editing baselines.

This is a research objective, not a result or a priority claim. Replace “proposed” only after the implementation and review confirm the capabilities. Do not claim first, universal semantic minimality, complete cross-language soundness, or a 9/10 rating on the strength of this design alone.

## Review limitations

- Full DeCoMo text and an official implementation were not obtained; its unknown matrix cells are intentionally unresolved.
- Paper-linked SynFix code was unavailable through the connected API.
- Source sections and artifact inventories were inspected; the entire upstream codebase of every method was not audited or executed.
- Withdrawal/publication status was checked on current primary records, but this targeted search cannot prove that no overlapping system exists.
- Benchmark contamination, gold leakage, license compatibility and model-port faithfulness require separate experimental audits.

Bibliography: `research/references.bib`. Machine-readable evidence and current artifact revisions: `research/related_work.json`.
