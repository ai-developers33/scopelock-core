# ScopeLock V2 acceptance ledger

This branch develops the December 7, 2026 V2 specification. Historical GPU
pilots belong to V1 and cannot support V2 effectiveness claims. A separate-agent
code, proof, contract and baseline audit approved only the exact nine-attempt
development pilot; the main V2 campaign remains blocked. See the
[review and its assumptions](independent_review.md).
No requested rating is an acceptance test; negative results must be retained.

| Workstream | Required evidence | Current status |
|---|---|---|
| Typed graph and seed attribution | Depth/cycle/ambiguity/unknown regressions | Implemented and tested for restricted fragments; unknown dependencies abstain |
| Finite region optimization | Exact small-model certificates and tamper tests | Five objectives; independent small-model enumeration; larger instances only feasible |
| Adaptive refinement | Justified obligations, bounded retries, abstention | Finite-catalog replay implemented and checked; arbitrary-program necessity unsupported |
| Preservation | Separate structural/interface/semantic outcomes | Bounded Python proofs and finite SQL/HCL observations; unsupported semantics unknown |
| Token constraints | Actual logits masks, accepting termination, live pilot | Implemented; tokenizer replay and nine-attempt pilot; whitespace/repetition failures observed |
| Independent verifier | Recomputed evidence and corruption rejection | Standalone entry point and adversarial checks; shared trusted libraries remain |
| Related work | Original sources, status, mechanism-level differences | Primary-source matrix and publication qualifications recorded; no priority claim |
| Public datasets | Pinned provenance, licenses, splits, compatibility | Inventory prepared; official V2 evaluation and main eligibility incomplete |
| Baselines | Faithful published methods or explicit omissions | Three live pilot arms; published adapters limited to fixed-response fixtures |
| GPU evaluation | Frozen protocol and complete raw model records | Exact nine-attempt pilot completed in Colab; archive verification pending; main blocked |
| Ablations and robustness | Live ablations and case-level outcomes | Not started |
| Statistics | Paired analysis, intervals, multiplicity control | Implemented and tested; no completed main dataset supports an inferential claim |
| Scalability and case studies | Actual timed runs and supported-domain cases | CPU controls through 10,000 lines and three synthetic engineering cases recorded |
| Manuscript | Every numerical claim mapped to raw evidence | Revised development draft and claims ledger; public/GPU result sections pending |
| Reproducibility and review | Clean install, commands, artifacts, review report | Source, locks, raw CPU evidence and review published; GPU archive and external rerun pending |

The 500 × 3 × 9 evaluation budget is a proposed target, not a completed count.
Finite permission-model optimality does not establish a globally smallest
semantic edit. Passing finite executable tests does not constitute a proof.

The final local suite passes 175 tests with no skips. CPU records include 3/3
accepted reference edits, 0/3 accepted unchanged controls, 15 objective/model
checks over three distinct finite models, and one finite-catalog refinement.
Those are mechanism controls, not live-model evaluations. The largest chain
certificate is 56,178,222 bytes; explicit path witnesses are a scalability
limitation. All figures and claims must retain these qualifications.

ScopeLock code is MIT licensed. Dataset and upstream implementation terms remain
separate. The full 15-phase acceptance criteria are **not yet satisfied**.

The completed pilot exposed additional decoder and comparator defects. The
[post-pilot review](v2_pilot_failure_review.md) records them separately from the
immutable pre-pilot approval and defines the next correction requirements.
