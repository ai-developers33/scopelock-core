"""Likelihood pilot regressions; toy tensors are tests, never LLM evidence."""
import importlib.util
import json
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from scopelock_map import llr_gate as gate
from scopelock_map.ast_units import partition_artifact


class ExactToyTokenizer:
    is_fast = True
    eos_token_id = 0

    def __init__(self, merge_start=None, merge_length=2):
        self.merge_start = merge_start
        self.merge_length = merge_length
        self.calls = []
        self.fragments = {0: "<EOS>"}
        self.ids = {}

    def __call__(self, text, **kwargs):
        self.calls.append((text, kwargs))
        tokens, offsets, cursor = [], [], 0
        while cursor < len(text):
            end = cursor + (self.merge_length if cursor == self.merge_start else 1)
            end = min(end, len(text))
            fragment = text[cursor:end]
            if fragment not in self.ids:
                value = len(self.fragments)
                self.ids[fragment] = value; self.fragments[value] = fragment
            tokens.append(self.ids[fragment]); offsets.append((cursor, end)); cursor = end
        return {"input_ids": tokens, "offset_mapping": offsets}

    def decode(self, ids, **kwargs):
        return "".join(self.fragments[i] for i in ids)

    def encode(self, *args, **kwargs):
        raise AssertionError("Separately tokenizing prompt/source or stop strings is forbidden")


class ToyModel:
    device = "cpu"

    def __init__(self, nan=False):
        self.calls = []; self.nan = nan

    def __call__(self, input_ids, **kwargs):
        import torch
        self.calls.append((input_ids.clone(), kwargs))
        ids = input_ids[0].tolist(); vocabulary = 128
        logits = torch.empty((1, len(ids), vocabulary), dtype=torch.float32)
        for position in range(len(ids)):
            observed = ids[position + 1] if position + 1 < len(ids) else 0
            probability = .80 + .01 * (position % 5)
            logits[0, position] = math.log((1 - probability) / (vocabulary - 1))
            logits[0, position, observed] = math.log(probability)
        if self.nan: logits[0, 0, 1] = float("nan")
        self.last_logits = logits
        return SimpleNamespace(logits=logits)


class LikelihoodNumericTests(unittest.TestCase):
    def diagnostic(self, **kwargs):
        defaults = dict(token_copy_logprobs=[math.log(.9), math.log(.8)],
                        token_alt_max_logprobs=[math.log(.05), math.log(.1)],
                        header_token_len=1, unit_id="u", lambda_penalty=.85)
        defaults.update(kwargs)
        return gate.compute_likelihood_diagnostic(**defaults)

    def test_heuristic_formula_without_boundary_or_probability_clamps(self):
        diagnostic = self.diagnostic()
        expected = max(math.log(.05) - math.log(.9 * .8), math.log(.1) - math.log(.8))
        self.assertAlmostEqual(diagnostic.divergence_score, expected)
        self.assertAlmostEqual(diagnostic.window_copy_probability, .72)
        self.assertEqual(diagnostic.scoring_token_count, 2)
        self.assertIn("heuristic", diagnostic.evidence_kind)
        self.assertFalse(hasattr(diagnostic, "certified_map_copy"))
        self.assertFalse(hasattr(diagnostic, "union_llr"))
        underflow = self.diagnostic(token_copy_logprobs=[-1000., -1000.], token_alt_max_logprobs=[-1., -1.])
        self.assertEqual(underflow.sum_log_window_copy, -2000.)
        self.assertEqual(underflow.window_copy_probability, 0.)
        self.assertTrue(underflow.window_copy_probability_underflow)
        self.assertEqual(underflow.divergence_score, 1999.)
        json.dumps(underflow.to_dict(), allow_nan=False)

    def test_invalid_probability_inputs_are_rejected(self):
        bad = [([.1], [-2.]), ([float("nan")], [-2.]), ([-2.], [float("inf")]),
               ([-float("inf")], [-2.]), ([math.log(.8)], [math.log(.3)]), ([True], [-2.])]
        for copy, alt in bad:
            with self.subTest(copy=copy, alt=alt), self.assertRaises(ValueError):
                self.diagnostic(token_copy_logprobs=copy, token_alt_max_logprobs=alt)
        with self.assertRaises(ValueError): self.diagnostic(token_copy_logprobs=[], token_alt_max_logprobs=[])
        with self.assertRaises(ValueError): self.diagnostic(token_alt_max_logprobs=[-1.])

    def test_local_retain_does_not_imply_global_posterior_optimality(self):
        # A fixed suffix is much likelier after the alternative prefix. This
        # is a mathematical regression, not a measured model improvement.
        diagnostic = self.diagnostic(token_copy_logprobs=[math.log(.9)],
            token_alt_max_logprobs=[math.log(.1)], lambda_penalty=.1)
        self.assertTrue(diagnostic.retain_heuristic)
        original_complete_score = math.log(.9) + math.log(.001)
        edited_complete_score = math.log(.1) + math.log(.999) - .1
        self.assertGreater(edited_complete_score, original_complete_score)

    def test_penalty_weights_and_header_validation_are_explicit(self):
        for penalty in (-1, float("inf"), float("nan"), True, "1"):
            with self.subTest(penalty=penalty), self.assertRaises(ValueError): self.diagnostic(lambda_penalty=penalty)
        with self.assertRaises(ValueError): self.diagnostic(weight_mode="typo")
        with self.assertRaises(ValueError): self.diagnostic(header_token_len=3)
        with self.assertRaises(ValueError): self.diagnostic(lambda_penalty=1e308, weight_mode="per_token")
        self.assertEqual(self.diagnostic(weight_mode="per_token").edit_threshold, 1.7)
        self.assertAlmostEqual(self.diagnostic(weight_mode="log_tokens").edit_threshold, .85 * (1 + .25 * math.log(2)))
        self.assertIsNone(self.diagnostic(header_token_len=0).header_peak_margin)
        self.assertIsNone(self.diagnostic(header_token_len=None).header_peak_margin)

    def test_slow_or_ambiguous_tokenizer_has_no_fallback(self):
        slow = ExactToyTokenizer(); slow.is_fast = False
        with self.assertRaises(gate.AlignmentUnavailable): gate.map_char_spans_to_token_indices("abc", slow)
        class Overlap(ExactToyTokenizer):
            def __call__(self, text, **kwargs):
                return {"input_ids": [1, 2], "offset_mapping": [(0, 1), (0, 1)]}
        with self.assertRaises(gate.AlignmentUnavailable): gate.map_char_spans_to_token_indices("é", Overlap())
        class Gap(ExactToyTokenizer):
            def __call__(self, text, **kwargs):
                return {"input_ids": [1], "offset_mapping": [(1, 2)]}
        with self.assertRaises(gate.AlignmentUnavailable): gate.map_char_spans_to_token_indices(" a", Gap())
        class Normalized(ExactToyTokenizer):
            def decode(self, ids, **kwargs): return "changed"
        with self.assertRaises(gate.AlignmentUnavailable): gate.map_char_spans_to_token_indices("abc", Normalized())


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch needed for tensor-level localization checks")
class LikelihoodForwardTests(unittest.TestCase):
    source = "def f():\n    return 1\ndef g():\n    return 2\n"

    def test_full_text_tokenized_once_and_chunks_match_reference(self):
        import torch
        partition = partition_artifact(self.source, "python")
        tokenizer, model = ExactToyTokenizer(), ToyModel()
        report = gate.run_parallel_prefill_llr_gate(model, tokenizer, "P", partition, logit_chunk_size=1)
        self.assertEqual(report.status, "AVAILABLE", report.reason)
        self.assertEqual(len(tokenizer.calls), 1)
        self.assertEqual(tokenizer.calls[0][0], "P" + self.source)
        self.assertFalse(tokenizer.calls[0][1]["add_special_tokens"])
        self.assertEqual(report.prompt_tokens, 1)
        self.assertEqual(report.total_input_tokens, 1 + len(self.source))
        self.assertEqual(len(model.calls), 1)
        ids = model.calls[0][0][0]
        logprobs = torch.log_softmax(model.last_logits[0].double(), dim=-1)
        expected = sum(float(logprobs[index - 1, ids[index]]) for index in range(1, 1 + len(partition.units[0].source_text)))
        self.assertAlmostEqual(report.unit_diagnostics["f"].sum_log_window_copy, expected, places=5)
        second = gate.run_parallel_prefill_llr_gate(ToyModel(), ExactToyTokenizer(), "P", partition, logit_chunk_size=7)
        self.assertEqual(second.unit_diagnostics, report.unit_diagnostics)
        self.assertFalse(hasattr(report, "should_append_at_eof"))
        self.assertFalse(hasattr(report, "certified_frozen_units"))
        json.dumps(report.to_dict(), allow_nan=False)

    def test_prompt_and_unit_crossing_tokens_abstain_before_model(self):
        partition = partition_artifact(self.source, "python")
        for merge, length in ((0, 2), (partition.units[0].end_char, 3)):
            tokenizer, model = ExactToyTokenizer(merge_start=merge, merge_length=length), ToyModel()
            report = gate.run_parallel_prefill_llr_gate(model, tokenizer, "P", partition)
            self.assertEqual(report.status, "UNAVAILABLE")
            self.assertIn("boundary", report.reason)
            self.assertEqual(model.calls, [])
            self.assertFalse(report.active_edit_units)

    def test_trailing_lf_token_window_keeps_authorized_span_unchanged(self):
        partition = partition_artifact(self.source, "python")
        unit = partition.units[0]
        original_span = unit.start_char, unit.end_char
        tokenizer = ExactToyTokenizer(merge_start=unit.end_char)
        report = gate.run_parallel_prefill_llr_gate(ToyModel(), tokenizer, "P", partition)
        self.assertEqual(report.status, "AVAILABLE", report.reason)
        diagnostic = report.unit_diagnostics[unit.unit_id]
        window = diagnostic.scoring_window
        self.assertEqual(report.boundary_policy, "unit_plus_adjacent_whitespace_token_window")
        self.assertEqual(diagnostic.boundary_policy, report.boundary_policy)
        self.assertEqual(window["authorized_source_chars"], list(original_span))
        self.assertEqual(window["scoring_source_chars"], [unit.start_char, unit.end_char + 1])
        self.assertEqual(window["extra_suffix_whitespace"], "\n")
        self.assertEqual(window["extra_prefix_whitespace"], "")
        self.assertEqual(window["unit_character_coverage"], 1.)
        self.assertEqual(window["probability_scope"], "expanded_scoring_window")
        self.assertEqual(len(window["full_text_token_indices"]), diagnostic.scoring_token_count)
        self.assertEqual((unit.start_char, unit.end_char), original_span)
        self.assertEqual(partition.source_text, self.source)

    def test_leading_whitespace_window_keeps_authorized_assignment_span(self):
        source = "a = 1; b = 2\n"
        partition = partition_artifact(source, "python")
        unit = partition.units[1]
        tokenizer = ExactToyTokenizer(merge_start=unit.start_char)
        report = gate.run_parallel_prefill_llr_gate(ToyModel(), tokenizer, "P", partition)
        self.assertEqual(report.status, "AVAILABLE", report.reason)
        window = report.unit_diagnostics[unit.unit_id].scoring_window
        self.assertEqual(window["extra_prefix_whitespace"], " ")
        self.assertEqual(window["authorized_source_chars"], [unit.start_char, unit.end_char])
        self.assertEqual(window["scoring_source_chars"][0], unit.start_char - 1)

    def test_window_cannot_absorb_nonwhitespace_protected_trivia(self):
        source = "def f():\n    return 1 # protected comment\n"
        partition = partition_artifact(source, "python")
        unit = partition.units[0]
        tokenizer, model = ExactToyTokenizer(merge_start=unit.end_char, merge_length=3), ToyModel()
        report = gate.run_parallel_prefill_llr_gate(model, tokenizer, "P", partition)
        self.assertEqual(report.status, "UNAVAILABLE")
        self.assertIn("nonwhitespace", report.reason)
        self.assertEqual(model.calls, [])

    def test_unaligned_header_is_unavailable_metric_not_fabricated_first_token(self):
        partition = partition_artifact(self.source, "python")
        tokenizer = ExactToyTokenizer(merge_start=1 + self.source.index(":"))
        report = gate.run_parallel_prefill_llr_gate(ToyModel(), tokenizer, "P", partition)
        self.assertEqual(report.status, "AVAILABLE", report.reason)
        self.assertIsNone(report.unit_diagnostics["f"].header_peak_margin)

    def test_no_context_truncation_empty_prompt_or_fallback_target(self):
        partition = partition_artifact(self.source, "python")
        model = ToyModel()
        report = gate.run_parallel_prefill_llr_gate(model, ExactToyTokenizer(), "P", partition, max_context_tokens=2)
        self.assertEqual(report.status, "UNAVAILABLE")
        self.assertIn("no truncation", report.reason)
        self.assertEqual(model.calls, [])
        report = gate.run_parallel_prefill_llr_gate(model, ExactToyTokenizer(), "", partition)
        self.assertEqual(report.status, "UNAVAILABLE")
        retained = gate.run_parallel_prefill_llr_gate(model, ExactToyTokenizer(), "P", partition, lambda_penalty=1000.)
        self.assertEqual(retained.status, "AVAILABLE")
        self.assertEqual(retained.active_edit_units, set())
        self.assertEqual(retained.heuristic_retained_units, {"f", "g"})

    def test_missing_eos_stays_unavailable_and_fences_are_not_stops(self):
        partition = partition_artifact(self.source, "python")
        tokenizer = ExactToyTokenizer(); tokenizer.eos_token_id = None
        report = gate.run_parallel_prefill_llr_gate(ToyModel(), tokenizer, "P", partition)
        self.assertEqual(report.status, "AVAILABLE")
        self.assertIsNone(report.eof_stop_probability)
        self.assertEqual(report.eof_status, "UNAVAILABLE_NO_VALID_EOS_ID")
        self.assertEqual(gate._eos_ids(ExactToyTokenizer(), 128), [0])

    def test_nonfinite_scores_abstain_with_no_partial_region(self):
        report = gate.run_parallel_prefill_llr_gate(ToyModel(nan=True), ExactToyTokenizer(), "P", partition_artifact(self.source, "python"))
        self.assertEqual(report.status, "UNAVAILABLE")
        self.assertIn("Non-finite", report.reason)
        self.assertEqual(report.active_edit_units, set())
        self.assertEqual(report.unit_diagnostics, {})

    def test_logit_normalization_uses_bounded_row_chunks(self):
        import torch
        original = torch.logsumexp
        shapes = []
        def observed(tensor, *args, **kwargs):
            shapes.append(tuple(tensor.shape))
            return original(tensor, *args, **kwargs)
        with patch.object(torch, "logsumexp", side_effect=observed):
            report = gate.run_parallel_prefill_llr_gate(ToyModel(), ExactToyTokenizer(), "P",
                partition_artifact(self.source, "python"), logit_chunk_size=3)
        self.assertEqual(report.status, "AVAILABLE", report.reason)
        self.assertGreater(sum(len(shape) == 2 for shape in shapes), 1)
        self.assertTrue(all(shape[0] <= 3 for shape in shapes if len(shape) == 2))


class PrefixRecheckTests(unittest.TestCase):
    source = "def f():\n    return 1\ndef g():\n    return 2\n"

    def report(self, score):
        report = gate.LikelihoodLocalizationReport("AVAILABLE", None, .85, "unit")
        base = gate.compute_likelihood_diagnostic([math.log(.5)], [math.log(.4)], 1, "g", .85)
        report.unit_diagnostics["g"] = replace(base, divergence_score=score, retain_heuristic=score < .85)
        return report

    def test_small_actual_threshold_crossing_is_reported(self):
        partition = partition_artifact(self.source, "python")
        with patch.object(gate, "run_parallel_prefill_llr_gate", return_value=self.report(.86)) as run:
            result = gate.reevaluate_downstream_frozen_units_llr(None, None, "P", partition,
                self.source.replace("return 1", "return 10"), self.report(.84), {"f"})
        self.assertEqual(result.status, "AVAILABLE")
        self.assertEqual(result.newly_suggested_units, {"g"})
        self.assertEqual(run.call_args.kwargs["weight_mode"], "unit")

    def test_already_above_threshold_does_not_fake_new_crossing(self):
        with patch.object(gate, "run_parallel_prefill_llr_gate", return_value=self.report(4.)):
            result = gate.reevaluate_downstream_frozen_units_llr(None, None, "P", partition_artifact(self.source, "python"),
                self.source.replace("return 1", "return 10"), self.report(1.), {"f"})
        self.assertEqual(result.status, "AVAILABLE")
        self.assertEqual(result.newly_suggested_units, set())

    def test_unavailable_or_unauthorized_changes_do_not_become_empty_success(self):
        partition = partition_artifact(self.source, "python")
        bad_candidates = [self.source.replace("return 2", "return 3"),
                          self.source.replace("return 1", "return 10") + "print('unauthorized')\n",
                          "def f(:\n"]
        for candidate in bad_candidates:
            with self.subTest(candidate=candidate):
                result = gate.reevaluate_downstream_frozen_units_llr(None, None, "P", partition, candidate, self.report(.1), {"f"})
                self.assertEqual(result.status, "UNAVAILABLE")
        unavailable = gate.LikelihoodLocalizationReport("UNAVAILABLE", "test alignment failed", .85, "unit")
        result = gate.reevaluate_downstream_frozen_units_llr(None, None, "P", partition,
            self.source.replace("return 1", "return 10"), unavailable, {"f"})
        self.assertEqual(result.status, "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
