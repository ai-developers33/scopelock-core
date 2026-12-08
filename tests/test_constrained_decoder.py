"""Real token-mask tests. These are unit/integration checks, not LLM accuracy runs."""
import importlib.util
import json
import os
import unittest
from pathlib import Path

from scopelock.automaton import assemble_strict_spliced_artifact, compile_splice_plan
from scopelock.constrained_decoder import (ConstrainedDecoder, ConstrainedGenerationError,
    GrammarSpec, UnsupportedGrammar, grammar_for_hole, validate_bound_completion)
from scopelock.pdg import extract_pdg


@unittest.skipUnless(importlib.util.find_spec("xgrammar"), "Install configs/decoder-requirements.lock for token-mask tests")
class TokenConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch, xgrammar
        cls.torch, cls.xgr = torch, xgrammar

    def decoder(self, tokens):
        info = self.xgr.TokenizerInfo(tokens + [b"<eos>"], stop_token_ids=[len(tokens)])
        return ConstrainedDecoder(tokenizer_info=info)

    def allowed(self, proc, prefix, size):
        scores = proc(self.torch.tensor([prefix], dtype=self.torch.long), self.torch.zeros((1, size)))
        return set(self.torch.where(self.torch.isfinite(scores[0]))[0].tolist())

    def test_multichar_token_mask_and_accepting_eos(self):
        decoder = self.decoder([b"ab", b"a", b"b", b"ac", b"x"])
        proc = decoder.processor(GrammarSpec("raw", 'root ::= "ab"'), 0)
        self.assertEqual(self.allowed(proc, [], 6), {0, 1})
        self.assertEqual(self.allowed(proc, [1], 6), {2})
        self.assertEqual(self.allowed(proc, [1, 2], 6), {5})
        result = proc.validate_completion([1, 2, 5])
        self.assertEqual(result["text"], "ab")
        self.assertEqual(result["mask_invocations"], 3)

    def test_incomplete_utf8_cannot_terminate(self):
        decoder = self.decoder([b"\xc3", b"\xa9", b"x", "é".encode()])
        proc = decoder.processor(GrammarSpec("raw", 'root ::= "é"'), 0)
        self.assertEqual(self.allowed(proc, [], 5), {0, 3})
        self.assertEqual(self.allowed(proc, [0], 5), {1})
        with self.assertRaises(ConstrainedGenerationError):
            proc.validate_completion([0])
        self.assertEqual(self.allowed(proc, [0, 1], 5), {4})
        self.assertEqual(proc.validate_completion([0, 1, 4])["text"], "é")

    def test_mask_cache_is_bound_to_grammar_and_prefix(self):
        decoder = self.decoder([b"a", b"b"])
        a = decoder.processor(GrammarSpec("raw", 'root ::= "a"'), 0)
        self.assertEqual(self.allowed(a, [], 3), {0})
        again = decoder.processor(GrammarSpec("raw", 'root ::= "a"'), 0)
        self.assertEqual(self.allowed(again, [], 3), {0})
        self.assertEqual(again.mask_cache_hits, 1)
        other = decoder.processor(GrammarSpec("raw", 'root ::= "b"'), 0)
        self.assertEqual(self.allowed(other, [], 3), {1})
        self.assertEqual(other.mask_cache_hits, 0)

    def test_prefix_mutation_and_early_eos_fail_closed(self):
        decoder = self.decoder([b"a", b"b"])
        proc = decoder.processor(GrammarSpec("raw", 'root ::= "ab"'), 0)
        self.allowed(proc, [], 3)
        self.allowed(proc, [0], 3)
        with self.assertRaises(ConstrainedGenerationError):
            self.allowed(proc, [1], 3)
        with self.assertRaises(ConstrainedGenerationError):
            proc.validate_completion([0, 2])

    def test_completion_cannot_bypass_every_mask_callback(self):
        proc = self.decoder([b"wholevalid"]).processor(GrammarSpec("raw", 'root ::= "wholevalid"'), 0)
        with self.assertRaises(ConstrainedGenerationError):
            proc.validate_completion([0])

    def test_python_header_call_arity_and_indentation_constraints(self):
        source = 'def f(x):\n    return callee(x)\n'
        good = 'def f(x, y):\n    return callee(x, y)\n'
        constraints = {'python_header': 'def f(x, y):', 'allowed_call_signatures': {'callee': [2]}}
        for text, expected in [(good, "PROVED"), (good.replace('callee(x, y)', 'callee(x)'), "VIOLATED"),
                               (good.replace('f(x, y)', 'f(x)'), "VIOLATED"),
                               (good.replace('    return', '  return'), "VIOLATED")]:
            self.assertEqual(validate_bound_completion(source, text, 'python', ('f',), constraints)['status'], expected)

    def test_empty_call_allowlist_really_excludes_calls(self):
        source = 'def f(x):\n    return callee(x)\n'
        self.assertEqual(validate_bound_completion(source, source, 'python', ('f',),
                         {'allowed_call_signatures': {}})['status'], 'VIOLATED')
        self.assertEqual(validate_bound_completion(source, 'def f(x):\n    return x\n', 'python', ('f',),
                         {'allowed_call_signatures': {}})['status'], 'PROVED')
        self.assertEqual(validate_bound_completion(source, source, 'python', ('f',),
                         {'allowed_call_signatures': {'callee': []}})['status'], 'VIOLATED')

    def test_sql_declared_schema_is_enforced(self):
        source = 'tax AS (SELECT amount AS total FROM sales)'
        constraints = {'sql_output_columns': ['total']}
        self.assertEqual(validate_bound_completion(source, source, 'sql', ('tax',), constraints)['status'], 'PROVED')
        self.assertEqual(validate_bound_completion(source, source.replace('AS total', 'AS leaked'), 'sql', ('tax',), constraints)['status'], 'VIOLATED')
        self.assertEqual(validate_bound_completion(source, source.replace('tax AS', 'secret AS'), 'sql', ('tax',),
                                                   grammar_only=True)['status'], 'VIOLATED')

    def test_iac_reference_allowlist_excludes_interpolation_bypass(self):
        source = 'resource "terraform_data" "demo" { input = terraform_data.upstream.output }'
        constraints = {'allowed_resource_references': ['terraform_data.upstream.output'], 'allowed_attribute_keys': ['input']}
        self.assertEqual(validate_bound_completion(source, source, 'iac', ('terraform_data.demo',), constraints)['status'], 'PROVED')
        bad = source.replace('terraform_data.upstream.output', 'terraform_data.secret.output')
        self.assertEqual(validate_bound_completion(source, bad, 'iac', ('terraform_data.demo',), constraints)['status'], 'VIOLATED')
        interpolation = source.replace('terraform_data.upstream.output', '"${terraform_data.secret.output}"')
        self.assertEqual(validate_bound_completion(source, interpolation, 'iac', ('terraform_data.demo',), constraints)['status'], 'VIOLATED')
        directive = source.replace('terraform_data.upstream.output', '"%{ if terraform_data.secret.output }x%{ endif }"')
        self.assertEqual(validate_bound_completion(source, directive, 'iac', ('terraform_data.demo',), constraints)['status'], 'VIOLATED')
        self.assertEqual(validate_bound_completion(source, source, 'iac', ('terraform_data.demo',), {'allowed_resource_references': []})['status'], 'VIOLATED')

    def test_unsupported_original_is_not_silently_rewritten(self):
        for source in ['class F:\n    pass\n', 'def f(xs):\n    return [x for x in xs]\n',
                       'def f(x):\n    return x.method()\n']:
            with self.assertRaises(UnsupportedGrammar):
                grammar_for_hole(source, 'python', ('f',))
        with self.assertRaises(UnsupportedGrammar):
            grammar_for_hole('def f(x):\n    return x\n', 'python', ('f',), {'imaginary_constraint': True})

    def test_actual_transformers_generate_calls_the_mask(self):
        # Tiny randomly initialized network: integration evidence, not pretrained
        # model quality or a paper experiment. A one-token grammar is deterministic.
        from transformers import GPT2Config, GPT2LMHeadModel
        model = GPT2LMHeadModel(GPT2Config(vocab_size=4, n_embd=8, n_layer=1, n_head=1,
                                         n_positions=16, bos_token_id=0, eos_token_id=3, pad_token_id=3)).eval()
        decoder = self.decoder([b"prompt", b"allowed", b"forbidden"])
        proc = decoder.processor(GrammarSpec('raw', 'root ::= "allowed"'), 1)
        result = model.generate(input_ids=self.torch.tensor([[0]]), attention_mask=self.torch.ones((1, 1), dtype=self.torch.long),
                                max_new_tokens=3, do_sample=False, logits_processor=[proc])
        evidence = proc.validate_completion(result[0, 1:].tolist())
        self.assertEqual(evidence['text'], 'allowed')
        self.assertGreaterEqual(evidence['mask_invocations'], 2)

    @unittest.skipUnless(os.environ.get('SCOPELOCK_TOKENIZER_TESTS') == '1', 'Opt in to cached research-tokenizer replay checks')
    def test_cached_research_tokenizers_byte_exact_mask_replay(self):
        # Known strings are replayed through masks; no weights or model inference.
        from transformers import AutoConfig, AutoTokenizer
        from huggingface_hub import snapshot_download
        root = Path(__file__).resolve().parents[1]
        source = 'def f(x):\n    return "é" if x > 0 else "中"\n'
        models = json.loads((root / 'configs/live_pilot.json').read_text())['models']
        for model in models:
            with self.subTest(model=model['id']):
                tokenizer_path = snapshot_download(model['id'], revision=model['tokenizer_revision'], local_files_only=True)
                model_path = snapshot_download(model['id'], revision=model['revision'], local_files_only=True)
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False, local_files_only=True)
                config = AutoConfig.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
                decoder = ConstrainedDecoder(tokenizer, config.vocab_size)
                proc = decoder.processor(grammar_for_hole(source, 'python', ('f',)), 0)
                ids = tokenizer.encode(source, add_special_tokens=False) + [tokenizer.eos_token_id]
                prefix = []
                for token in ids:
                    allowed = self.allowed(proc, prefix, config.vocab_size)
                    self.assertIn(token, allowed)
                    prefix.append(token)
                evidence = proc.validate_completion(ids)
                self.assertEqual(evidence['text'], source)
                self.assertEqual(evidence['mask_invocations'], len(ids))


class StrictAssemblyTests(unittest.TestCase):
    source = 'def f(x):\n    return x\n\ndef protected(x):\n    return x * 2\n'

    def test_frozen_bytes_preserved_and_output_not_sanitized(self):
        plan = compile_splice_plan(extract_pdg(self.source, 'python'), {'f'})
        replacement = 'def f(x):\n    return x + 1\n'
        result = assemble_strict_spliced_artifact(plan, {0: replacement})
        self.assertEqual(result, self.source.replace('return x\n', 'return x + 1\n', 1))
        for bad in [replacement + '\ndef escaped():\n    pass\n', replacement.replace('def f', 'def renamed'), 'def f(:\n']:
            with self.assertRaises((ValueError, SyntaxError)):
                assemble_strict_spliced_artifact(plan, {0: bad})

    def test_terminal_comment_cannot_swallow_protected_declaration(self):
        source = 'def f(x):\n    return x\ndef stable(x):\n    return x\n'
        plan = compile_splice_plan(extract_pdg(source, 'python'), {'f'})
        with self.assertRaises(ValueError):
            assemble_strict_spliced_artifact(plan, {0: 'def f(x):\n    return x #'})

    def test_missing_extra_and_corrupted_plan_rejected(self):
        plan = compile_splice_plan(extract_pdg(self.source, 'python'), {'f'})
        for generations in [{}, {0: plan.holes[0].original_text, 1: 'extra'}]:
            with self.assertRaises(ValueError):
                assemble_strict_spliced_artifact(plan, generations)
        plan.total_original_chars += 1
        with self.assertRaises(ValueError):
            assemble_strict_spliced_artifact(plan, {0: plan.holes[0].original_text})


if __name__ == '__main__':
    unittest.main()
