"""Authored CPU regression controls; no pretrained weights or candidate execution."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'revised'))
import torch
import xgrammar as xgr
from scopelock.constrained_decoder import (
    EditableHole,TokenConstraintContext,ScopeLockTokenConstraintProcessor,
    DecodingRejected,UnsupportedDecoding,validate_python_hole,compile_splice_plan,
    assemble_spliced_artifact,parse_source_envelope)
from scopelock.dev_decode import generate_envelope_attempt
from scopelock.pdg import extract_pdg

SOURCE='def f(x):\n    return x\n'


def context(pieces, width=96):
    info=xgr.TokenizerInfo(pieces,vocab_size=width,stop_token_ids=[0])
    return TokenConstraintContext(SimpleNamespace(eos_token_id=0),width,tokenizer_info=info)


def hole(**kwargs):
    return EditableHole(0,('f',),'python',SOURCE,'',**kwargs)


def processor(pieces,h=None):
    c=context(pieces)
    return ScopeLockTokenConstraintProcessor(None,h or hole(),1,context=c,model_vocab_size=96)


def callback_sequence(p,ids):
    prefix=[17]
    for token in ids:
        scores=torch.zeros((1,96));scores[0,-1]=100
        masked=p(torch.tensor([prefix]),scores)
        if not torch.isfinite(masked[0,token]):raise AssertionError(f'fixture token {token} masked')
        prefix.append(token)
    return p.finalize(ids)


class DecoderHardeningTests(unittest.TestCase):
    def test_real_mask_masks_padding_and_early_eos(self):
        payload=json.dumps({'source':SOURCE},separators=(',',':')).encode()
        p=processor([b'<eos>',payload,b'invalid'])
        scores=torch.zeros((1,96));scores[0,95]=100
        out=p(torch.tensor([[17]]),scores)
        self.assertTrue(torch.isneginf(out[0,95]));self.assertTrue(torch.isneginf(out[0,0]))
        self.assertEqual(int(out.argmax()),1)
        p(torch.tensor([[17,1]]),torch.zeros((1,96)))
        self.assertEqual(p.finalize([1,0])['source'],SOURCE)

    def test_all_masked_fails_closed(self):
        p=processor([b'<eos>',b')'])
        with self.assertRaises(DecodingRejected):p(torch.tensor([[17]]),torch.zeros((1,96)))

    def test_model_vocabulary_width_mismatch_rejected(self):
        p=processor([b'<eos>',b'{'])
        with self.assertRaises(DecodingRejected):p(torch.tensor([[17]]),torch.zeros((1,97)))

    def test_no_callback_or_skipped_step_rejected(self):
        payload=json.dumps({'source':SOURCE},separators=(',',':')).encode()
        p=processor([b'<eos>',payload])
        with self.assertRaises(DecodingRejected):p.finalize([1,0])
        with self.assertRaises(DecodingRejected):p(torch.tensor([[17,1]]),torch.zeros((1,96)))

    def test_incomplete_json_cannot_accept_eos_or_finalize(self):
        p=processor([b'<eos>',b'{"source":',b'"x"}'])
        p(torch.tensor([[17]]),torch.zeros((1,96)))
        out=p(torch.tensor([[17,1]]),torch.zeros((1,96)))
        self.assertTrue(torch.isneginf(out[0,0]))
        with self.assertRaises(DecodingRejected):p.finalize([1,0])

    def test_literal_locked_header_rejects_valid_json_with_changed_signature(self):
        good=json.dumps({'source':SOURCE},separators=(',',':')).encode()
        bad=json.dumps({'source':'def f(y):\n    return y\n'},separators=(',',':')).encode()
        p=processor([b'<eos>',good,bad],hole(required_header_prefix='def f(x):'))
        out=p(torch.tensor([[17]]),torch.zeros((1,96)))
        self.assertTrue(torch.isfinite(out[0,1]));self.assertTrue(torch.isneginf(out[0,2]))
        p(torch.tensor([[17,1]]),torch.zeros((1,96)))
        result=p.finalize([1,0])
        self.assertEqual(result['telemetry']['locked_header'],'def f(x):\n')

    def test_header_grammar_does_not_claim_body_python_validity(self):
        bad='def f(x):\n    return +\n'
        p=processor([b'<eos>',json.dumps({'source':bad},separators=(',',':')).encode()],hole(required_header_prefix='def f(x):'))
        p(torch.tensor([[17]]),torch.zeros((1,96)))
        p(torch.tensor([[17,1]]),torch.zeros((1,96)))
        with self.assertRaises(DecodingRejected):p.finalize([1,0])

    def test_valid_one_line_python_passes_postcheck(self):
        source='def f(x): return x\n'
        p=processor([b'<eos>',json.dumps({'source':source},separators=(',',':')).encode()])
        self.assertEqual(callback_sequence(p,[1,0])['source'],source)

    def test_unicode_byte_fragments_preserve_json_and_eos_constraints(self):
        pieces=[b'<eos>',b'{"source":"def f(x):\\n    return \'',b'\xe2',b'\x82\xac',b"'\\n\"}"]
        p=processor(pieces)
        prefix=[17]
        for token in [1,2,3,4,0]:
            out=p(torch.tensor([prefix]),torch.zeros((1,96)))
            self.assertTrue(torch.isfinite(out[0,token]))
            if token==3:self.assertTrue(torch.isneginf(out[0,0]))
            prefix.append(token)
        self.assertIn('€',p.finalize(prefix[1:])['source'])

    def test_global_declaration_and_interface_are_postchecks(self):
        with self.assertRaises(DecodingRejected):
            validate_python_hole('def f(x):\n    global SECRET\n    return x\n',hole(forbidden_global_mutations=('SECRET',)))
        with self.assertRaises(DecodingRejected):
            validate_python_hole('def f(y):\n    return y\n',hole(required_header_prefix='def f(x):'))

    def test_adapter_allows_only_new_optional_parameters(self):
        h=hole(required_header_prefix='def f(x',required_param_names=('x',))
        self.assertEqual(validate_python_hole('def f(x, fee=5):\n    return x + fee\n',h)['syntax'],'PASS')
        with self.assertRaises(DecodingRejected):validate_python_hole('def f(x, fee):\n    return x + fee\n',h)

    def test_unsupported_domains_abstain_explicitly(self):
        for domain in ['sql','iac']:
            h=EditableHole(0,('f',),domain,'original','')
            with self.assertRaises(UnsupportedDecoding):ScopeLockTokenConstraintProcessor(None,h,1,model_vocab_size=96)

    def test_assembly_requires_every_hole_and_rejects_extra(self):
        plan=compile_splice_plan(extract_pdg(SOURCE,'python'),{'f'})
        for values in [{},{0:SOURCE,1:SOURCE}]:
            with self.assertRaises(DecodingRejected):assemble_spliced_artifact(plan,values)

    def test_assembly_rejects_comment_boundary_and_declaration_rename(self):
        original=SOURCE+'def stable(x):\n    return x\n'
        plan=compile_splice_plan(extract_pdg(original,'python'),{'f'})
        for bad in ['def f(x):\n    return x #','def other(x):\n    return x\n','def f(x):\n    return x\n@lambda fn: fn\n']:
            with self.assertRaises(DecodingRejected):assemble_spliced_artifact(plan,{0:bad})
        result,validity=assemble_spliced_artifact(plan,{0:SOURCE.replace('return x','return x + 1')},enforce_automaton=False)
        self.assertTrue(validity[0]);self.assertIn('def stable(x):\n    return x\n',result)

    def test_no_duplicate_or_extra_envelope_keys(self):
        for raw in ['{"source":"x","source":"y"}','{"source":"x","other":1}']:
            with self.assertRaises(DecodingRejected):parse_source_envelope(raw)

    def test_actual_hf_generate_callback_tiny_random_model(self):
        # This is a forced authored token sequence through real HF generation,
        # NOT pretrained inference or evidence of editing quality.
        from transformers import GPT2Config,GPT2LMHeadModel,LogitsProcessor
        payload=json.dumps({'source':SOURCE},separators=(',',':')).encode()
        p=processor([b'<eos>',payload,b'prompt'])
        model=GPT2LMHeadModel(GPT2Config(vocab_size=96,n_layer=1,n_head=1,n_embd=16,n_positions=32,
            bos_token_id=2,eos_token_id=0,pad_token_id=0)).eval()
        class ForceFixture(LogitsProcessor):
            def __call__(self,input_ids,scores):
                scores.fill_(-float('inf'));scores[:,1 if input_ids.shape[1]==1 else 0]=0;return scores
        with torch.inference_mode():
            ids=model.generate(torch.tensor([[2]]),attention_mask=torch.ones((1,1),dtype=torch.long),
                max_new_tokens=3,do_sample=False,eos_token_id=0,pad_token_id=0,
                logits_processor=[ForceFixture(),p])
        self.assertEqual(ids[0].tolist(),[2,1,0])
        self.assertEqual(p.mask_applications,2)
        self.assertEqual(p.finalize([1,0])['source'],SOURCE)


class AdapterControlTests(unittest.TestCase):
    def make(self,payload,skip_callbacks=False,fail=False):
        ctx=context([b'<eos>',payload.encode(),b'prompt'])
        class Tokenizer:
            eos_token_id=0;chat_template='authored test template'
            def apply_chat_template(self,messages,**kwargs):return json.dumps(messages)
            def __call__(self,text,**kwargs):return {'input_ids':torch.tensor([[2]]),'attention_mask':torch.ones((1,1),dtype=torch.long)}
            def decode(self,ids,**kwargs):return ''.join(['<eos>',payload,'prompt'][int(i)] for i in ids)
        class Model:
            config=SimpleNamespace(vocab_size=96,max_position_embeddings=32)
            generation_config=SimpleNamespace(eos_token_id=0);device='cpu'
            def generate(self,**kwargs):
                prefix=[2]
                for token in [1,0]:
                    if not skip_callbacks:
                        scores=torch.zeros((1,96))
                        for p in kwargs['logits_processor']:scores=p(torch.tensor([prefix]),scores)
                    prefix.append(token)
                    if fail:raise RuntimeError('authored generation failure')
                return torch.tensor([prefix])
        return Model(),Tokenizer(),ctx

    def test_matched_arms_same_prompt_ids_and_static_checks(self):
        payload=json.dumps({'source':SOURCE},separators=(',',':'))
        rows=[]
        for masked in [False,True]:
            model,tok,ctx=self.make(payload)
            with patch('scopelock.dev_decode.model_context',return_value=ctx):
                rows.append(generate_envelope_attempt(model,tok,SOURCE,'Preserve the function',masked=masked,max_input_tokens=8,max_new_tokens=4))
        self.assertTrue(all(r['status']=='accepted' for r in rows),rows)
        self.assertEqual(rows[0]['prompt'],rows[1]['prompt']);self.assertEqual(rows[0]['prompt_token_ids'],rows[1]['prompt_token_ids'])
        self.assertEqual([r['mask_applications'] for r in rows],[0,2])
        self.assertEqual(base64.b64decode(rows[1]['raw_bytes_base64']).decode(),payload)
        self.assertTrue(rows[1]['raw_bytes_captured_before_analysis'])

    def test_missing_callbacks_cannot_return_accepted(self):
        model,tok,ctx=self.make(json.dumps({'source':SOURCE}),skip_callbacks=True)
        with patch('scopelock.dev_decode.model_context',return_value=ctx):
            r=generate_envelope_attempt(model,tok,SOURCE,'Edit',masked=True,max_input_tokens=8,max_new_tokens=4)
        self.assertEqual(r['status'],'rejected');self.assertEqual(r['generated_token_ids'],[1,0])
        self.assertEqual(r['mask_applications'],0)

    def test_invalid_python_retains_raw_before_rejection(self):
        payload=json.dumps({'source':'def f(:\n'},separators=(',',':'))
        model,tok,ctx=self.make(payload)
        with patch('scopelock.dev_decode.model_context',return_value=ctx):
            r=generate_envelope_attempt(model,tok,SOURCE,'Edit',masked=True,max_input_tokens=8,max_new_tokens=4)
        self.assertEqual(r['status'],'rejected');self.assertIsNone(r['source'])
        self.assertEqual(base64.b64decode(r['raw_bytes_base64']).decode(),payload)

    def test_both_arms_recheck_identical_declared_envelope_language(self):
        # Valid general JSON with extra formatting is outside this compact
        # protocol. The unmasked arm must not receive a broader postcheck.
        payload=json.dumps({'source':SOURCE},indent=2)
        for masked in [False,True]:
            model,tok,ctx=self.make(payload)
            with patch('scopelock.dev_decode.model_context',return_value=ctx):
                r=generate_envelope_attempt(model,tok,SOURCE,'Edit',masked=masked,max_input_tokens=8,max_new_tokens=4)
            self.assertEqual(r['status'],'rejected')

    def test_generation_exception_retains_unknown_token_total(self):
        model,tok,ctx=self.make(json.dumps({'source':SOURCE}),fail=True)
        with patch('scopelock.dev_decode.model_context',return_value=ctx):
            r=generate_envelope_attempt(model,tok,SOURCE,'Edit',masked=False,max_input_tokens=8,max_new_tokens=4)
        self.assertEqual(r['status'],'error');self.assertIsNone(r['generated_tokens'])
        self.assertEqual(r['charged_generation_tokens'],4)
        self.assertGreaterEqual(r['timings']['generation_seconds'],0)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    files=['constrained_decoder.py','dev_decode.py']
    receipt={'schema':'scopelock.decoder-fixed-tests.v1','evidence_kind':'authored_cpu_regressions_and_tiny_random_hf_callback_not_pretrained_inference',
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skips':len(result.skipped),'passed':result.wasSuccessful(),
        'files_sha256':{p:hashlib.sha256((ROOT/'revised/scopelock'/p).read_bytes()).hexdigest() for p in files},
        'versions':{},'scope':'JSON envelope; optional immutable single-line Python header token lock; Python AST/interface postchecks; SQL/IaC unsupported'}
    from importlib.metadata import version
    for name in ['torch','transformers','xgrammar','apache-tvm-ffi','tokenizers']:
        receipt['versions'][name]=version(name)
    (ROOT/'results/decoder_fixes.json').write_text(json.dumps(receipt,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
