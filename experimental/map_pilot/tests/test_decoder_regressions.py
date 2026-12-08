"""Decoder regressions: deterministic control doubles and real CPU token masks.

These tests do not run model weights, download anything, or execute candidates.
"""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scopelock_map.ast_units import partition_artifact, PartitionError
from scopelock_map.compiler_oracle import CompilerResult, CompilerDiagnostic
from scopelock_map.llr_gate import LikelihoodLocalizationReport
from scopelock_map.decoding_methods import (
    MAPCodeEditingEngine, TrackedLogitsProcessor, GenerationRejected, BudgetExceeded,
    source_schema, patch_schema, parse_schema_payload, extract_code_from_response,
    splice_edited_units, apply_aider_search_replace_blocks,
)

try:
    import torch
    import xgrammar as xgr
    HAS_MASK_RUNTIME = True
except ImportError:
    HAS_MASK_RUNTIME = False

ORIGINAL = 'def f(x):\n    return x\n\ndef stable(x):\n    return x\n'


def dummy_model(vocab_size=96):
    return SimpleNamespace(config=SimpleNamespace(vocab_size=vocab_size),
                           generation_config=SimpleNamespace(eos_token_id=1),device='cpu')


def dummy_tokenizer():
    return SimpleNamespace(eos_token_id=1,chat_template='test_template',
        apply_chat_template=lambda messages,**kwargs:json.dumps(messages))


def analyzer(status):
    diagnostics=[] if status != 'VIOLATED' else [CompilerDiagnostic('test_stub',2,'type_error','candidate mismatch')]
    return CompilerResult(status,diagnostics,0.0,'test_stub',assumptions=['deterministic unit-test double'])


class ScriptedEngine(MAPCodeEditingEngine):
    """No model inference; exercises retry/scope/control flow only."""
    def __init__(self, outputs, *, config=None):
        super().__init__(dummy_model(),dummy_tokenizer(),'test_double',config=config)
        self.outputs=iter(outputs)
    def _generate(self,prompt,schema):
        output=next(self.outputs)
        self.used_tokens+=3
        self.calls.append({'prompt':prompt,'schema':schema,'raw_output':output,'output_tokens':3,
                           'status':'ok','evidence_kind':'deterministic_test_double'})
        return output


class TestDecoderControlRegressions(unittest.TestCase):
    def test_exact_patch_keys_and_json_duplicates(self):
        schema=patch_schema(['f'])
        valid=json.dumps({'replacements':{'f':'def f(x):\n    return x + 1\n'}})
        self.assertEqual(set(parse_schema_payload(valid,schema)['replacements']),{'f'})
        for invalid in [
            '{"replacements":{}}',
            '{"replacements":{"stable":"pass"}}',
            '{"replacements":{"f":"pass","f":"other"}}',
            '{"replacements":{"f":"pass"},"append":"evil"}',
            '{"replacements":{"f":"   "}}',
        ]:
            with self.subTest(invalid=invalid),self.assertRaises(GenerationRejected):
                parse_schema_payload(invalid,schema)

    def test_source_values_can_express_optional_parameter_edit(self):
        source='def price(amount, fee=5):\n    return amount + fee\n'
        self.assertEqual(parse_schema_payload(json.dumps({'source':source}),source_schema())['source'],source)
        self.assertEqual(parse_schema_payload(json.dumps({'replacements':{'price':source}}),patch_schema(['price']))['replacements']['price'],source)

    def test_fence_extraction_never_repairs_incomplete_generation(self):
        with self.assertRaises(GenerationRejected):
            extract_code_from_response('```python\ndef f():\n    return 1\n')
        self.assertEqual(extract_code_from_response('```python\ndef f():\n    return 1\n```'),
                         'def f():\n    return 1\n')

    def test_strict_splice_blocks_decorator_escape_and_append(self):
        part=partition_artifact(ORIGINAL,'python')
        with self.assertRaises(PartitionError):
            splice_edited_units(part,{'f':'def f(x):\n    return x\n@lambda fn: (lambda x: 99)\n'})
        with self.assertRaises(GenerationRejected):
            splice_edited_units(part,{},appended_code='stable = lambda x: 99\n')

    def test_search_replace_is_strict_approximation(self):
        source='a = 1\na = 1\n'
        block='<<<<<<< SEARCH\na = 1\n=======\na = 2\n>>>>>>> REPLACE'
        self.assertIsNone(apply_aider_search_replace_blocks(source,block))
        valid='<<<<<<< SEARCH\na = 1\n=======\na = 2\n>>>>>>> REPLACE'
        self.assertEqual(apply_aider_search_replace_blocks('a = 1\n',valid),'a = 2\n')

    def test_same_region_retry_then_accepts(self):
        outputs=[json.dumps({'replacements':{'f':'def f(x):\n    return "bad"\n'}}),
                 json.dumps({'replacements':{'f':'def f(x):\n    return x + 1\n'}})]
        engine=ScriptedEngine(outputs,config={'max_generations':2,'max_total_new_tokens':8})
        report=LikelihoodLocalizationReport('AVAILABLE',None,.85,'unit',active_edit_units={'f'},heuristic_retained_units={'stable'})
        with patch('scopelock_map.decoding_methods.run_parallel_prefill_llr_gate',return_value=report), \
             patch.object(engine,'_analyze',side_effect=[analyzer('VIOLATED'),analyzer('PASS')]):
            row=engine.run_method(ORIGINAL,'Add one to f','python','likelihood_localized')
        self.assertTrue(row['accepted'])
        self.assertEqual([e['authorized_units'] for e in row['attempts']],[['f'],['f']])
        self.assertIn('def stable(x):\n    return x\n',row['candidate'])
        self.assertEqual(row['budget_charged_tokens'],6)
        self.assertEqual(row['compiler_unfrozen_units'],[])
        self.assertIn('candidate mismatch',row['calls'][1]['prompt'])

    def test_unknown_analyzer_abstains_without_retry(self):
        engine=ScriptedEngine([ORIGINAL],config={'max_generations':2})
        with patch.object(engine,'_analyze',return_value=analyzer('UNKNOWN')):
            row=engine.run_method(ORIGINAL,'Edit f','python','full_regeneration')
        self.assertFalse(row['accepted']);self.assertEqual(len(row['calls']),1)
        self.assertEqual(row['compiler']['status'],'UNKNOWN')

    def test_repeat_detection_does_not_rerun_compiler(self):
        engine=ScriptedEngine([ORIGINAL,ORIGINAL],config={'max_generations':2})
        with patch.object(engine,'_analyze',return_value=analyzer('VIOLATED')) as analyze:
            row=engine.run_method(ORIGINAL,'Edit f','python','preservation_prompt')
        self.assertFalse(row['accepted']);self.assertEqual(analyze.call_count,1)
        self.assertEqual(row['attempts'][-1]['status'],'repeated_generation')

    def test_no_unavailable_localizer_or_empty_region_fallback(self):
        for report in [LikelihoodLocalizationReport('UNAVAILABLE','ambiguous tokens',.85,'unit'),
                       LikelihoodLocalizationReport('AVAILABLE',None,.85,'unit')]:
            engine=ScriptedEngine([])
            with patch('scopelock_map.decoding_methods.run_parallel_prefill_llr_gate',return_value=report):
                row=engine.run_method(ORIGINAL,'Edit f','python','likelihood_localized')
            self.assertFalse(row['accepted']);self.assertEqual(row['calls'],[])

    def test_configuration_rejects_unbounded_retry_or_vocab_mismatch(self):
        with self.assertRaises(ValueError):
            MAPCodeEditingEngine(dummy_model(),dummy_tokenizer(),'test',config={'max_generations':3})
        model=dummy_model();model.get_output_embeddings=lambda:SimpleNamespace(weight=SimpleNamespace(shape=(97,2)))
        with self.assertRaises(ValueError):MAPCodeEditingEngine(model,dummy_tokenizer(),'test')


@unittest.skipUnless(HAS_MASK_RUNTIME,'torch and pinned xgrammar required')
class TestRealSchemaMask(unittest.TestCase):
    def make_processor(self,vocab,*,schema=None,vocab_size=96,stop=1):
        info=xgr.TokenizerInfo(vocab,vocab_size=vocab_size,stop_token_ids=[stop])
        schema=schema or source_schema()
        compiled=xgr.GrammarCompiler(info,max_threads=1).compile_json_schema(
            schema,any_whitespace=False,indent=None,separators=(',',':'),strict_mode=True,any_order=False)
        processor=TrackedLogitsProcessor(prompt_length=1,vocab_size=vocab_size,stop_ids=[stop],
            deadline=time.monotonic()+30,xgr=xgr,compiled=compiled,tokenizer_info=info,schema_digest='test')
        return processor

    def test_padding_and_early_eos_masked_actual_callback(self):
        text=json.dumps({'source':'def price(amount, fee=5):\n    return amount + fee\n'},separators=(',',':'))
        p=self.make_processor([text.encode(),b'<eos>',b'invalid'])
        scores=torch.zeros((1,96));scores[0,95]=100
        masked=p(torch.tensor([[7]]),scores)
        self.assertTrue(torch.isneginf(masked[0,95]));self.assertTrue(torch.isneginf(masked[0,1]))
        self.assertEqual(int(masked.argmax()),0)
        after=p(torch.tensor([[7,0]]),torch.zeros((1,96)))
        self.assertTrue(torch.isfinite(after[0,1]))
        self.assertEqual(p.finalize([0,1],None),text)
        self.assertEqual(p.mask_invocations,2)

    def test_complete_output_without_callbacks_is_rejected(self):
        p=self.make_processor([b'{"source":"pass\\n"}',b'<eos>'])
        with self.assertRaises(GenerationRejected):p.finalize([0],None)

    def test_incomplete_json_at_token_cap_is_rejected(self):
        p=self.make_processor([b'{"source":',b'<eos>',b'"pass"}'])
        p(torch.tensor([[7]]),torch.zeros((1,96)))
        with self.assertRaises(GenerationRejected):p.finalize([0],None)

    def test_unicode_bytes_and_multi_character_tokens(self):
        p=self.make_processor([b'{"source":"',b'<eos>',b'\xe2',b'\x82\xac',b'"}'])
        prefix=[7]
        for token in [0,2,3,4,1]:
            masked=p(torch.tensor([prefix]),torch.zeros((1,96)))
            self.assertTrue(torch.isfinite(masked[0,token]))
            prefix.append(token)
        self.assertEqual(p.finalize(prefix[1:],None),'{"source":"€"}')

    def test_unauthorized_patch_key_is_masked(self):
        good=b'{"replacements":{"f":"def f():\\n    return 1\\n"}}'
        bad=b'{"replacements":{"stable":"def stable():\\n    return 0\\n"}}'
        p=self.make_processor([good,b'<eos>',bad],schema=patch_schema(['f']))
        masked=p(torch.tensor([[7]]),torch.zeros((1,96)))
        self.assertTrue(torch.isfinite(masked[0,0]));self.assertTrue(torch.isneginf(masked[0,2]))

    def test_generation_exception_records_unknown_count_and_charge(self):
        class Tok:
            eos_token_id=1;chat_template='test'
            def apply_chat_template(self,messages,**kwargs):return 'prompt'
            def __call__(self,*args,**kwargs):return {'input_ids':torch.tensor([[7]]),'attention_mask':torch.tensor([[1]])}
            def decode(self,ids,**kwargs):return 'known test prefix'
        class Model:
            config=SimpleNamespace(vocab_size=96);generation_config=SimpleNamespace(eos_token_id=1);device='cpu'
            def generate(self,**kwargs):
                processor=kwargs['logits_processor'][0]
                processor(torch.tensor([[7]]),torch.zeros((1,96)))
                processor(torch.tensor([[7,4]]),torch.zeros((1,96)))
                raise RuntimeError('injected post-token generation failure')
        engine=MAPCodeEditingEngine(Model(),Tok(),'test',config={'max_new_tokens':5,'max_total_new_tokens':5})
        row=engine.run_method(ORIGINAL,'Edit f','python','full_regeneration')
        self.assertFalse(row['accepted']);self.assertIsNone(row['output_tokens'])
        self.assertEqual(row['observed_output_tokens'],1);self.assertEqual(row['budget_charged_tokens'],5)
        self.assertEqual(row['calls'][0]['observed_partial_token_ids'],[4])

    def test_context_exhaustion_happens_before_inference(self):
        class Tok:
            eos_token_id=1;chat_template='test'
            def apply_chat_template(self,*args,**kwargs):return 'prompt'
            def __call__(self,*args,**kwargs):return {'input_ids':torch.zeros((1,10),dtype=torch.long)}
        engine=MAPCodeEditingEngine(dummy_model(),Tok(),'test',config={'max_new_tokens':5,'max_context_tokens':12})
        row=engine.run_method(ORIGINAL,'Edit f','python','full_regeneration')
        self.assertFalse(row['accepted']);self.assertEqual(row['output_tokens'],0)
        self.assertEqual(row['calls'][0]['exception_type'],'BudgetExceeded')

    def test_incomplete_completion_validation_timing_survives_rejection(self):
        class Tok:
            eos_token_id=1;chat_template='test'
            def apply_chat_template(self,*args,**kwargs):return 'prompt'
            def __call__(self,*args,**kwargs):return {'input_ids':torch.tensor([[7]])}
            def decode(self,ids,**kwargs):return 'def f(x):\n    return x\n'
        class Model:
            config=SimpleNamespace(vocab_size=96);generation_config=SimpleNamespace(eos_token_id=1);device='cpu'
            def generate(self,**kwargs):
                kwargs['logits_processor'][0](torch.tensor([[7]]),torch.zeros((1,96)))
                return torch.tensor([[7,4]])
        engine=MAPCodeEditingEngine(Model(),Tok(),'test',config={'max_generations':1,'max_new_tokens':1})
        row=engine.run_method(ORIGINAL,'Edit f','python','full_regeneration')
        self.assertFalse(row['accepted'])
        self.assertIn('explicit EOS',row['calls'][0]['error'])
        self.assertGreaterEqual(row['calls'][0]['completion_validation_seconds'],0)
        self.assertEqual(row['output_tokens'],1)

    @unittest.skipUnless(os.environ.get('SCOPELOCK_TOKENIZER_TESTS')=='1','explicit cached-tokenizer replay opt-in')
    def test_cached_qwen_tokenizer_full_model_vocabulary(self):
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer,AutoConfig
        snapshot=snapshot_download('Qwen/Qwen2.5-Coder-3B-Instruct',revision='488639f1ff808d1d3d0ba301aef8c11461451ec5',local_files_only=True)
        tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        config=AutoConfig.from_pretrained(snapshot,local_files_only=True)
        model=SimpleNamespace(config=config,device='cpu',generation_config=SimpleNamespace(eos_token_id=tokenizer.eos_token_id))
        engine=MAPCodeEditingEngine(model,tokenizer,'cached-tokenizer-test')
        schema=patch_schema(['price']);compiled,_=engine._compile_schema(schema)
        p=TrackedLogitsProcessor(prompt_length=1,vocab_size=config.vocab_size,stop_ids=engine.stop_ids,
             deadline=time.monotonic()+60,xgr=engine.xgr,compiled=compiled,tokenizer_info=engine.info,schema_digest='cached')
        text=json.dumps({'replacements':{'price':'def price(amount, fee=5):\n    return amount + fee\n'}},separators=(',',':'))
        ids=tokenizer.encode(text,add_special_tokens=False)+[tokenizer.eos_token_id]
        prefix=[0]
        for token in ids:
            scores=torch.zeros((1,config.vocab_size));scores[0,-1]=100
            masked=p(torch.tensor([prefix]),scores)
            self.assertTrue(torch.isneginf(masked[0,-1]))
            self.assertTrue(torch.isfinite(masked[0,token]),f'token {token}')
            prefix.append(token)
        self.assertEqual(p.finalize(ids,tokenizer),text)
        self.assertEqual(p.mask_invocations,len(ids))


if __name__=='__main__':unittest.main()
