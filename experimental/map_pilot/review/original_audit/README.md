# Original notebook audit snapshots

These files record the audit of the unchanged uploaded notebook with SHA-256
`d37b95aa35f2b069e43024bc2087317086da7b42db18899793bb2954dccc4a57`.
The numeric probability examples and injected logits are diagnostic controls,
not model-performance observations. The original notebook's six tests passed
while the additional counterexamples exposed failures.

The dataset audit initially recorded CanItEdit's Hugging Face card declaration
of MIT. Later inspection found the original repository's BSD 3-Clause License
with Machine Learning Restriction. The original audit snapshot is retained for
traceability; the current preparation manifest and `../../THIRD_PARTY_NOTICES.md`
record both declarations and the unresolved discrepancy. Project MIT licensing
does not replace benchmark terms; the pilot performs no model training.

Some snapshot paths refer to the temporary extraction directory used during the
audit. The original uploaded notebook remains the authoritative source for
reproducing those original-code checks. Revised implementation and review
evidence are in the parent `review/` directory and package source.
