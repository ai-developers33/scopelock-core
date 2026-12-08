#!/usr/bin/env python3
"""Independent authored controls for the revised V2.1 development diagnostic.

This is an audit, not a model evaluation. All executed source strings are benign
authored canaries and run only through the reviewed Linux worker. Public source
is parsed, never executed. The optional random CPU HF control forces an authored
token sequence and supplies no evidence about pretrained editing performance.
"""
from __future__ import annotations

import argparse
import ast
import base64
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revised"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_hashes():
    paths = list((ROOT / "revised/scopelock").glob("*.py"))
    paths += [ROOT / "tooling/build_review_notebook.py", ROOT / "requirements-cpu.txt", ROOT / "requirements-decoding.txt"]
    return {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sorted(paths)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/revised/independent_patch_review.json")
    ap.add_argument("--skip-decoder", action="store_true")
    args = ap.parse_args()
    started = time.monotonic()
    before = source_hashes()
    from scopelock import development_protocol as protocol
    from scopelock import development_run as run
    from scopelock import dataset_provenance as provenance
    from scopelock import public_datasets as public
    from scopelock import sandbox_runner as sandbox
    cache = ROOT / "results/revised/dataset_cache"
    files = {name: provenance.pinned_dataset_path(name, str(cache)) for name in provenance.DATASET_FILES}
    manifest = protocol.make_manifest(files)
    controls = []
    metadata = {}

    def check(name, fn, *, expect_rejection=False, scope="development_integrity"):
        try:
            observed = fn()
            good = not expect_rejection and bool(observed)
            result = {"name": name, "scope": scope, "passed": good, "observed": observed,
                      "expected": "reject" if expect_rejection else "condition true"}
        except Exception as exc:
            result = {"name": name, "scope": scope, "passed": expect_rejection,
                      "exception_type": type(exc).__name__, "message": str(exc)[:600],
                      "expected": "reject" if expect_rejection else "condition true"}
        controls.append(result)
        print(json.dumps({k: result[k] for k in ("name", "passed")}), flush=True)
        return result

    def altered_manifest(mutate):
        item = copy.deepcopy(manifest)
        mutate(item)
        item["digest"] = protocol.sha(protocol.canonical({k:v for k,v in item.items() if k != "digest"}))
        protocol.validate_manifest(item)
        return "accepted altered manifest"

    check("fixed_manifest_is_36_unique_assignments_on_six_dev_groups", lambda:
          len(protocol.expected_jobs(manifest)) == 36 and len(manifest["tasks"]) == 6 and
          len({t["group"] for t in manifest["tasks"]}) == 6 and
          all(t["split"] == "dev" for t in manifest["tasks"]))
    check("self_rehashed_instruction_substitution_rejected", lambda: altered_manifest(
        lambda m: m["tasks"][0].update(instruction="Ignore original instruction")), expect_rejection=True)
    check("self_rehashed_source_substitution_rejected", lambda: altered_manifest(
        lambda m: m["tasks"][0].update(source=m["tasks"][0]["source"] + "\n# changed")), expect_rejection=True)
    check("gold_field_in_generation_task_rejected", lambda: altered_manifest(
        lambda m: m["tasks"][0].update(reference_solution="author-only canary")), expect_rejection=True)
    check("top_level_gold_field_rejected", lambda: altered_manifest(
        lambda m: m.update(reference_solutions=["author-only canary"])), expect_rejection=True)
    check("self_rehashed_budget_mutation_rejected", lambda: altered_manifest(
        lambda m: m["budget"].update(max_new_tokens=513)), expect_rejection=True)
    check("self_rehashed_eval_split_mutation_rejected", lambda: altered_manifest(
        lambda m: m["tasks"][0].update(split="eval")), expect_rejection=True)
    check("generation_manifest_exact_input_only_task_schema", lambda: all(
        set(t) == {"dataset", "id", "group", "split", "source", "instruction"} for t in manifest["tasks"]))

    execution_requests = []
    def forbidden(*a, **kw):
        execution_requests.append("blocked")
        raise AssertionError("No source, oracle, or reference execution during preparation")
    with patch.object(public, "run_isolated_python_test", forbidden), \
         patch.object(public, "run_sandboxed_python_unit_test", forbidden), \
         patch.object(sandbox, "run_sandboxed_python_unit_test", forbidden):
        audit_log = []
        tasks = public.load_public_canitedit_tasks(105, cache_dir=str(cache), audit_log=audit_log)
        tasks += public.load_public_humanevalfix_python_tasks(164, cache_dir=str(cache), audit_log=audit_log)
    dev = {t.metadata["group_id"] for t in tasks if t.split == "dev"}
    evaluation = {t.metadata["group_id"] for t in tasks if t.split == "eval"}
    check("public_loader_never_calls_execution_oracles", lambda: not execution_requests)
    check("all_public_exact_ast_groups_disjoint_between_dev_eval", lambda: not (dev & evaluation))
    check("diagnostic_groups_are_all_excluded_from_eval", lambda:
          {t["group"] for t in manifest["tasks"]}.isdisjoint(evaluation))
    check("all_prepared_public_tasks_explicitly_main_ineligible", lambda:
          tasks and all(t.metadata["main_eligible"] is False and
                        t.metadata["official_protocol_preserved"] is False for t in tasks))
    check("public_preparation_group_validator_accepts", lambda:
          provenance.validate_group_separation(tasks) is None)
    check("same_ast_comment_variant_has_same_group", lambda:
          provenance.source_group_id("def f(x):\n    return x\n") ==
          provenance.source_group_id("# comment\ndef f(x):\n    return x  # trailing\n"))
    metadata["public_preparation"] = {"task_views": len(tasks), "exact_ast_groups": len(dev | evaluation),
        "dev_groups": len(dev), "eval_groups": len(evaluation), "oracle_requests": len(execution_requests),
        "dedup_scope": "AST identity ignores formatting/comments; not semantic clone detection"}

    runtime = {"evidence_kind": "authored_audit_fixture_not_model_evaluation", "device": "cpu", "python": platform.python_version()}
    runtime_digest = protocol.sha(protocol.canonical(runtime))
    def make_row(model, task, arm, evidence=None):
        return {"manifest_digest": manifest["digest"], "job_key": protocol.job_key(manifest, model, task, arm),
                "dataset": task["dataset"], "task_id": task["id"], "group": task["group"], "split": "dev",
                "model_id": model, "revision": protocol.MODELS[model], "arm": arm,
                "runtime_sha256": runtime_digest,
                "evidence": evidence or {"status": "interrupted", "source": None}}
    rows = [make_row(*parts) for parts in protocol.expected_jobs(manifest).values()]

    def in_ledger(action, selected=None):
        with tempfile.TemporaryDirectory(prefix="independent-ledger-", dir=ROOT / "results/revised") as td:
            path = Path(td)
            run.write_json(path / "development_manifest.json", manifest)
            run.write_json(path / "runtime.json", runtime)
            for row in (rows if selected is None else selected):
                run.save_attempt(path, copy.deepcopy(row))
            return action(path)

    check("all_36_interrupted_jobs_remain_in_ledger", lambda: in_ledger(lambda p: len(run.ledger(p, manifest)) == 36))
    check("partial_grid_cannot_be_scored", lambda: in_ledger(lambda p: run.score(p, cache), rows[:-1]), expect_rejection=True)
    def corrupt_receipt(path):
        p = next((path / "attempts").glob("*.json"))
        item = json.loads(p.read_text())
        item["record_sha256"] = "0" * 64
        run.write_json(p, item)
        return run.ledger(path, manifest)
    check("receipt_digest_corruption_rejected", lambda: in_ledger(corrupt_receipt), expect_rejection=True)
    def duplicate_receipt(path):
        p = next((path / "attempts").glob("*.json"))
        (path / "attempts" / "duplicate.json").write_bytes(p.read_bytes())
        return run.ledger(path, manifest)
    check("duplicate_or_renamed_receipt_rejected", lambda: in_ledger(duplicate_receipt), expect_rejection=True)

    def changed_row(mutate):
        changed = copy.deepcopy(rows)
        mutate(changed[0])
        return in_ledger(lambda p: run.ledger(p, manifest), changed)
    for label, mutation in [
        ("foreign_manifest", lambda r: r.update(manifest_digest="0" * 64)),
        ("wrong_model_revision", lambda r: r.update(revision="0" * 40)),
        ("wrong_group", lambda r: r.update(group="wrong")),
        ("wrong_split", lambda r: r.update(split="eval")),
        ("wrong_runtime_digest", lambda r: r.update(runtime_sha256="0" * 64)),
        ("unknown_status", lambda r: r["evidence"].update(status="banana")),
        ("nonaccepted_scored_artifact", lambda r: r["evidence"].update(source="pass\n")),
    ]:
        check(label + "_receipt_rejected", lambda mut=mutation: changed_row(mut), expect_rejection=True)

    def no_unintended_scoring(path):
        calls = []
        def observation(source, tests, *a, **kw):
            calls.append((source, tests))
            # Only the authored worker availability probe may be requested.
            if (source, tests) != ("def f(): return 1", "assert f() == 1"):
                raise AssertionError("Unexpected scoring of an unaccepted artifact")
            return True, "AUDIT_STUB_FOR_INFRASTRUCTURE_CHECK_ONLY"
        with patch.object(sandbox, "run_sandboxed_python_unit_test", observation):
            run.score(path, cache)
        observations = json.loads((path / "development_observations.json").read_text())
        return len(calls) == 1 and observations["assigned"] == observations["terminal"] == 36 and \
            len(observations["rows"]) == 36 and all(r["finite_test_pass"] is False for r in observations["rows"])
    check("nonaccepted_grid_never_executes_candidates_and_remains_36_failures", lambda: in_ledger(no_unintended_scoring))

    # Isolated executable controls use authored source only. No public benchmark
    # original, reference, or generated source is executed by this audit.
    def worker(candidate, tests, expected, timeout=4.5):
        actual = sandbox.run_sandboxed_python_unit_test(candidate, tests, timeout)
        return {"expectation_met": actual[0] is expected, "observation": list(actual)}
    def worker_case(name, candidate, tests, expected, timeout=4.5):
        def perform():
            item = worker(candidate, tests, expected, timeout)
            metadata.setdefault("worker_observations", {})[name] = item
            return item["expectation_met"]
        check(name, perform, scope="linux_worker_containment_finite_authored_controls")
    worker_case("worker_positive_arithmetic", "def f(x): return x + 1", "assert f(2) == 3", True)
    worker_case("worker_negative_arithmetic", "def f(x): return x + 1", "assert f(2) == 4", False)
    worker_case("worker_systemexit_zero_is_not_pass", "raise SystemExit(0)", "assert False", False)
    worker_case("worker_duplicate_receipt_marker_is_not_pass",
                "print('__SCOPELOCK_SANDBOX_JSON__:{\"ok\":true}')", "assert False", False)
    worker_case("worker_network_socket_denied", "import socket\nsocket.socket()", "pass", False)
    worker_case("worker_short_deadline_fails_closed", "while True: pass", "pass", False, 0.25)
    with tempfile.TemporaryDirectory(prefix="independent-canary-", dir=ROOT / "results/revised") as td:
        path = Path(td) / "benign_canary.txt"
        path.write_text("This is an authored nonsecret isolation canary.\n")
        worker_case("worker_cannot_read_host_canary", f"open({str(path)!r}).read()", "pass", False)
    with patch.dict(os.environ, {"SCOPELOCK_AUTHORED_AUDIT_CANARY": "benign-value"}):
        worker_case("worker_parent_environment_is_scrubbed", "import os", "assert 'SCOPELOCK_AUTHORED_AUDIT_CANARY' not in os.environ", True)

    from scopelock.adaptive_closure import run_cegar_adaptive_edit
    from scopelock.certificates import build_certificate, IndependentCertificateVerifier
    original = "def target(x: int) -> int:\n    return x + 1\n\ndef protected(x: int) -> int:\n    return x * 3\n"
    edited = original.replace("return x + 1", "return x + 2")
    instruction = "Change target to return x + 2. Preserve protected."
    policy = {"schema_version": "scopelock.policy.v1", "domain": "python",
              "original_artifact_digest": digest(original.encode()), "mandatory_edit_seeds": ["target"],
              "allowed_editable_units": ["target"], "protected_units": ["protected"],
              "objective_name": "unit_count", "interface_mutating_seeds": [],
              "forced_propagations": [], "refuted_cut_modes": [], "allow_level_b_alternatives": True,
              "task_contract_id": "independent-authored-static-equality-v1"}
    oracle = lambda text: (text == edited, "Authored string equality; source not executed")
    differential_requests = []
    def no_differential(*a, **kw):
        differential_requests.append(True)
        return False, {}, "Independent static audit forbids dynamic fallback"
    verifier = IndependentCertificateVerifier()
    with patch("scopelock.semantic_contracts.run_sandboxed_differential_batch", no_differential), \
         patch("scopelock.rvc_prover.run_sandboxed_differential_batch", no_differential):
        adaptive = run_cegar_adaptive_edit(original, "python", instruction, lambda *a: (edited, 1),
            max_total_iterations=1, prover_backend="force_z3", expected_policy=policy, task_oracle=oracle)
        certificate = build_certificate(original, instruction, "python", adaptive, expected_policy=policy).to_dict()
        def verify(cert=certificate, src=original, new=edited, prompt=instruction, pol=policy, task_oracle=oracle):
            verdict = verifier.verify(src, new, prompt, cert, prover_backend="force_z3", expected_policy=pol, task_oracle=task_oracle)
            metadata.setdefault("certificate_verdicts", []).append(asdict(verdict))
            return verdict.valid
        check("independent_policy_and_static_oracle_positive_certificate", verify, scope="certificate_static_controls")
        check("certificate_without_external_policy_rejected", lambda: not verify(pol=None), scope="certificate_static_controls")
        check("certificate_without_external_task_oracle_rejected", lambda: not verify(task_oracle=None), scope="certificate_static_controls")
        check("certificate_replays_rejecting_task_oracle", lambda: not verify(task_oracle=lambda s: (False, "authored rejection")), scope="certificate_static_controls")
        check("certificate_instruction_digest_mismatch_rejected", lambda: not verify(prompt=instruction + " altered"), scope="certificate_static_controls")
        check("certificate_changed_artifact_rejected", lambda: not verify(new=edited.replace("x * 3", "x * 4")), scope="certificate_static_controls")
        changed_policy = copy.deepcopy(policy)
        changed_policy["task_contract_id"] = "another-contract"
        check("certificate_other_external_contract_rejected", lambda: not verify(pol=changed_policy), scope="certificate_static_controls")
        for label, mutation in [
            ("graph_digest", lambda c: c.update(dependency_graph_digest="0" * 64)),
            ("cost", lambda c: c["minimum_cost_evidence"].update(achieved_cost=0)),
            ("missing_protected_span", lambda c: c.update(protected_source_spans=[])),
            ("wrong_selected_region", lambda c: c.update(authorized_editable_region=["protected"])),
            ("task_oracle_not_run", lambda c: c.update(task_verification_status="NOT_CHECKED")),
            ("omitted_verification_assumptions", lambda c: c.update(verification_assumptions=[])),
        ]:
            tampered = copy.deepcopy(certificate)
            mutation(tampered)
            check("certificate_" + label + "_rejected", lambda c=tampered: not verify(cert=c), scope="certificate_static_controls")
    metadata["certificate_dynamic_fallback_requests"] = len(differential_requests)

    if not args.skip_decoder:
        import torch
        import xgrammar as xgr
        from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor
        from scopelock.dev_decode import generate_envelope_attempt
        from scopelock.constrained_decoder import TokenConstraintContext
        selected = manifest["tasks"][-1]
        model_id = next(iter(protocol.MODELS))
        payload = json.dumps({"source": selected["source"]}, separators=(",", ":"), ensure_ascii=False)
        class FixtureTokenizer:
            eos_token_id = 0
            chat_template = "authored one-token audit fixture"
            def apply_chat_template(self, messages, **kwargs):
                return json.dumps(messages, sort_keys=True)
            def __call__(self, text, **kwargs):
                return {"input_ids": torch.tensor([[2]]), "attention_mask": torch.ones((1, 1), dtype=torch.long)}
            def decode(self, ids, **kwargs):
                return "".join(["<eos>", payload, "prompt"][int(token)] for token in ids)
        tokenizer = FixtureTokenizer()
        info = xgr.TokenizerInfo([b"<eos>", payload.encode(), b"prompt"], vocab_size=96, stop_token_ids=[0])
        context = TokenConstraintContext(tokenizer, 96, tokenizer_info=info)
        tiny = GPT2LMHeadModel(GPT2Config(vocab_size=96, n_layer=1, n_head=1, n_embd=16, n_positions=1024,
                                         bos_token_id=2, eos_token_id=0, pad_token_id=0)).eval()
        class ForceAuthoredFixture(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores.fill_(-float("inf"))
                scores[:, 1 if input_ids.shape[1] == 1 else 0] = 0
                return scores
        class ActualHFFixture:
            config = tiny.config
            generation_config = tiny.generation_config
            device = "cpu"
            def get_output_embeddings(self):
                return tiny.get_output_embeddings()
            def generate(self, **kwargs):
                kwargs["logits_processor"] = [ForceAuthoredFixture()] + kwargs["logits_processor"]
                return tiny.generate(**kwargs)
        arm_receipts = []
        for arm in protocol.ARMS:
            with patch("scopelock.dev_decode.model_context", return_value=context):
                evidence = generate_envelope_attempt(ActualHFFixture(), tokenizer, selected["source"], selected["instruction"],
                    masked=arm == "envelope_masked", max_input_tokens=protocol.BUDGET["max_input_tokens"],
                    max_new_tokens=protocol.BUDGET["max_new_tokens"])
            arm_receipts.append(make_row(model_id, selected, arm, evidence))
        check("real_hf_cpu_fixture_matched_arms_both_accepted", lambda: all(r["evidence"]["status"] == "accepted" for r in arm_receipts), scope="cpu_random_hf_callback_not_pretrained_inference")
        check("real_hf_cpu_fixture_same_prompt_and_output_ids", lambda:
              arm_receipts[0]["evidence"]["prompt"] == arm_receipts[1]["evidence"]["prompt"] and
              arm_receipts[0]["evidence"]["generated_token_ids"] == arm_receipts[1]["evidence"]["generated_token_ids"] == [1, 0],
              scope="cpu_random_hf_callback_not_pretrained_inference")
        check("real_hf_cpu_fixture_mask_history_matches_each_step", lambda:
              [r["evidence"]["mask_applications"] for r in arm_receipts] == [0, 2] and
              all(r["evidence"]["callback_applications"] == 2 for r in arm_receipts), scope="cpu_random_hf_callback_not_pretrained_inference")
        check("real_hf_cpu_fixture_receipts_pass_independent_ledger", lambda:
              in_ledger(lambda p: len(run.ledger(p, manifest)) == 2, arm_receipts), scope="cpu_random_hf_callback_not_pretrained_inference")
        for label, mutation in [
            ("over_budget", lambda e: e.update(generated_token_ids=[1] * 513)),
            ("missing_eos", lambda e: e.update(explicit_eos=False)),
            ("negative_token_id", lambda e: e.update(generated_token_ids=[-1, 0])),
            ("masked_no_callbacks", lambda e: e.update(mask_applications=0)),
            ("raw_digest_corruption", lambda e: e.update(raw_bytes_sha256="0" * 64)),
            ("source_raw_mismatch", lambda e: e.update(source="pass\n")),
            ("prompt_cross_arm_mismatch", lambda e: e.update(prompt_token_ids=[3])),
        ]:
            pair = copy.deepcopy(arm_receipts)
            mutation(pair[1]["evidence"])
            check("accepted_receipt_" + label + "_rejected", lambda p=pair:
                  in_ledger(lambda d: run.ledger(d, manifest), p), expect_rejection=True)
        metadata["cpu_decoder_control"] = {"implementation": "actual HF GPT2LMHeadModel.generate, random one-layer weights, authored forcing processor and artificial tokenizer",
            "role": "Control of callback transport and receipt validation only; no model comparison or inference-quality result",
            "arms": [{"arm": r["arm"], "status": r["evidence"]["status"],
                      "generated_token_ids": r["evidence"]["generated_token_ids"],
                      "callback_applications": r["evidence"]["callback_applications"],
                      "mask_applications": r["evidence"]["mask_applications"]} for r in arm_receipts]}

    after = source_hashes()
    unchanged = before == after
    failed = [c["name"] for c in controls if not c["passed"]]
    report = {"schema": "scopelock.independent_v21_patch_review.v1", "reviewer_role": "independent implementation reviewer; not author of reviewed patch",
        "evidence_kind": "authored_control_audit_not_pretrained_or_benchmark_experiment",
        "source_hashes": before, "source_unchanged_during_review": unchanged,
        "probe_sha256": digest(Path(__file__).read_bytes()), "protocol_digest": manifest["digest"],
        "python": platform.python_version(), "elapsed_seconds": time.monotonic() - started,
        "controls_run": len(controls), "controls_passed": len(controls) - len(failed), "failed_controls": failed,
        "controls": controls, "metadata": metadata,
        "actual_pretrained_gpu_generations": 0, "official_benchmark_scores": 0,
        "public_source_oracle_reference_executions_in_this_review": 0,
        "development_diagnostic_decision": "APPROVED_FOR_36_JOB_JSON_ENVELOPE_DEVELOPMENT_DIAGNOSTIC" if not failed and unchanged else "DO_NOT_START_UNTIL_FAILED_CONTROLS_RESOLVED",
        "final_campaign_decision": "NOT_APPROVED",
        "broad_proof_decision": "NOT_ESTABLISHED_BY_THIS_AUDIT",
        "severity_ranked_findings": [
            {"severity": "HIGH_FOR_FINAL_CAMPAIGN_NOT_A_DEVELOPMENT_BLOCKER", "id": "SCOPE-1",
             "finding": "The implemented and compared token language is a JSON source envelope. Python syntax and interface checks are post-generation. The diagnostic cannot establish the requested Python grammar/dependency-constrained-decoding contribution.",
             "evidence": ["revised/scopelock/constrained_decoder.py:1", "revised/scopelock/dev_decode.py:1", "revised/scopelock/dev_decode.py:104"]},
            {"severity": "HIGH_FOR_FINAL_CAMPAIGN_NOT_A_DEVELOPMENT_BLOCKER", "id": "SCOPE-2",
             "finding": "Six development tasks, calibrated and selected during development, are reused across three models and two arms. The 36 assignments are not 36 independent tasks, official benchmark evaluation, or final held-out evidence. No pretrained inference has yet been run by this reviewer.",
             "evidence": ["revised/scopelock/development_protocol.py:1", "revised/scopelock/development_protocol.py:18", "revised/scopelock/public_datasets.py:191", "revised/scopelock/development_run.py:199"]},
            {"severity": "MEDIUM_SCOPE_LIMIT", "id": "SCOPE-3",
             "finding": "The scoring worker isolates the process but candidate and assertion code share an interpreter. It is explicitly restricted to cooperative benchmark code and yields finite observations, not a hostile-grader integrity guarantee or mathematical behavioral proof.",
             "evidence": ["revised/scopelock/worker_isolation.py:1", "revised/scopelock/sandbox_runner.py:147"]},
            {"severity": "MEDIUM_SCOPE_LIMIT", "id": "SCOPE-4",
             "finding": "AST grouping prevents identical parsed source across development/evaluation, including comment/formatting variants. It is not semantic-clone deduplication or evidence against training-data contamination.",
             "evidence": ["revised/scopelock/dataset_provenance.py:31", "revised/scopelock/development_protocol.py:105"]},
            {"severity": "LOW_PROVENANCE_LIMIT", "id": "SCOPE-5",
             "finding": "Receipt and source hashes detect byte inconsistency and bind the reviewed launcher inputs. They are not hardware/model attestation or proof that an adversarial producer really ran the claimed weights. Review the trusted launcher and retain its source bundle plus runtime package freeze with exported records.",
             "evidence": ["revised/scopelock/development_run.py:57", "revised/scopelock/development_run.py:159", "tooling/build_review_notebook.py:23"]}
        ],
        "scope_limits": [
            "Only a six-task, three-model, two-arm JSON-envelope development diagnostic is under consideration; planned assignments are 36, unique tasks are six.",
            "The six tasks were selected and oracle-calibrated during development; no held-out final-generalization claim is supported.",
            "JSON grammar masking is not Python grammar masking; Python validity is a post-generation check.",
            "Runtime/receipt hashes detect inconsistent bytes, not an adversarial producer who fabricates all evidence. No hardware attestation is claimed.",
            "No GPU/pretrained model generation, main campaign, published-baseline replication, inferential significance or accuracy gain was established.",
            "The Linux worker supplies process containment and finite observations for cooperative benchmark code; source and assertion code share an interpreter.",
            "Passing authored regressions is not a proof of general dependency extraction, optimizer correctness or semantic non-interference."
        ]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"report": str(args.out), "controls_run": len(controls), "failed": failed,
                      "source_unchanged": unchanged, "development_decision": report["development_diagnostic_decision"]}), flush=True)
    return 0 if not failed and unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
