"""Read-only V2.1 decoder audit with authored CPU fixtures, never LLM results.

Does not load model weights, run benchmark harnesses, or execute generated code.
"""
from __future__ import annotations
import ast
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'source'))
from scopelock.constrained_decoder import (EditableHole, FrozenSpan, PushdownSplicePlan,
    IncrementalParserState, advance_parser_state, ScopeLockTokenConstraintProcessor,
    VocabularyPieceIndex, assemble_spliced_artifact)

findings=[]
def add(identifier,confirmed,lines,details,severity='high',kind='authored_cpu_probe'):
    row={'id':identifier,'confirmed':bool(confirmed),'severity':severity,'evidence_kind':kind,
         'source_lines':lines,'details':details}
    findings.append(row);print(json.dumps(row),flush=True)

class Pieces:
    def __init__(self,pieces,eos=0):self.pieces=pieces;self.eos_token_id=eos;self.vocab_size=len(pieces)
    def __len__(self):return len(self.pieces)
    def decode(self,ids,**kwargs):return ''.join(self.pieces[int(i)] for i in ids)

def hole(domain='python',uid='f',**kwargs):
    return EditableHole(0,(uid,),domain,'def f():\n    return 1\n','',**kwargs)

def proc(pieces,h=None,grammar=True,dependency=True):
    tok=Pieces(pieces);return ScopeLockTokenConstraintProcessor(tok,h or hole(),1,grammar,dependency)

# Yes: designated runtime callback really changes logits.
p=proc(['<eos>',')','def f():\n    return 1\n'])
out=p(np.array([[91]]),np.zeros((1,3)))
add('actual_token_mask_callback',np.isneginf(out[0,1]),['constrained_decoder.py:585-605','gpu_baselines_and_runner.py:212-218','gpu_baselines_and_runner.py:280-293'],{'bad_closer_logit':str(out[0,1]),'mask_applications':p.mask_applications},'info')

p=proc(['<eos>',')','```'])
invalid=p.compute_invalid_token_ids([]);out=p(np.array([[91]]),np.zeros((1,3)))
add('all_masked_fails_open',len(invalid)==3 and bool(np.isfinite(out).all()),['constrained_decoder.py:594-604'],{'invalid_ids':sorted(invalid),'returned_scores':out.tolist()})

p=proc(['<eos>',')','```']);out=p(np.array([[91]]),np.zeros((1,8)))
add('model_vocab_tail_unmasked',bool(np.isfinite(out[0,3:]).all()),['constrained_decoder.py:382-388','constrained_decoder.py:594-604'],{'tokenizer_vocab':3,'score_width':8,'unmasked_ids':np.where(np.isfinite(out[0]))[0].tolist()})

p=proc(['<eos>','def f():\n    return "\ufffd',')','```'])
invalid=p.compute_invalid_token_ids([1])
add('unicode_prefix_disables_eos_and_grammar_checks',0 not in invalid and 2 not in invalid,['constrained_decoder.py:464-473'],{'prefix':p.tokenizer.decode([1]),'invalid_ids':sorted(invalid),'eos_allowed':0 not in invalid})

bad='def f():\n    return +\n'
s=advance_parser_state(IncrementalParserState('python'),bad)
try:ast.parse(bad);syntax=False
except SyntaxError:syntax=True
add('lexical_acceptance_is_not_python_grammar',syntax and s is not None and s.is_accepting_for_eos(),['constrained_decoder.py:158-166','constrained_decoder.py:261-350'],{'source':bad,'python_syntax_error':syntax,'eos_accepting':s.is_accepting_for_eos() if s else None})

valid='def f(): return 1\n';ast.parse(valid)
s=advance_parser_state(IncrementalParserState('python'),valid)
add('valid_one_line_function_cannot_terminate',s is not None and not s.is_accepting_for_eos(),['constrained_decoder.py:162-163','constrained_decoder.py:265-267'],{'source':valid,'python_ast_valid':True,'eos_accepting':s.is_accepting_for_eos() if s else None})

s=advance_parser_state(IncrementalParserState('python'),'def f():\n    """doc')
s2=advance_parser_state(s,'""') if s else None
add('triple_quote_token_chunk_inconsistency',s2 is not None and s2.is_accepting_for_eos(),['constrained_decoder.py:205','constrained_decoder.py:232-235'],{'initial_inside_triple_quote':s.in_triple_double if s else None,'after_two_closing_quotes':asdict(s2) if s2 else None})

p=proc(['<eos>','def f():\nreturn 1\n','safe'],hole(required_header_prefix='def f():'))
invalid=p.compute_invalid_token_ids([])
add('header_prefix_return_skips_grammar_check',1 not in invalid,['constrained_decoder.py:494-516'],{'invalid_indentation_token_allowed':1 not in invalid,'token':p.vindex.pieces[1]})

p=proc(['<eos>','def f():\n    global',' SECRET','\n'],hole(forbidden_global_mutations=('SECRET',)))
invalid=p.compute_invalid_token_ids([1])
add('declared_global_name_not_enforced_across_tokens',2 not in invalid,['constrained_decoder.py:566-573'],{'prefix':p.vindex.pieces[1],'candidate_piece':p.vindex.pieces[2],'allowed':2 not in invalid})

p=proc(['<eos>','SELECT COUNT(*)',' FROM t;','\n'],hole('sql','final_select'))
invalid=p.compute_invalid_token_ids([1])
add('valid_sql_aggregate_suffix_rejected',2 in invalid,['constrained_decoder.py:207-208','constrained_decoder.py:335-346','constrained_decoder.py:485-492'],{'prefix':'SELECT COUNT(*)','valid_continuation':' FROM t;','masked':2 in invalid,'eos_allowed':0 not in invalid})

p=proc(['<eos>','WITH c AS (SELECT 1 AS x)',' SELECT x FROM c;','\n'],EditableHole(0,('c','final_select'),'sql','WITH c AS (SELECT 1 AS x) SELECT x FROM c;',''))
invalid=p.compute_invalid_token_ids([1])
add('full_sql_baseline_cannot_generate_after_first_cte',2 in invalid,['constrained_decoder.py:457-460','constrained_decoder.py:485-492','gpu_baselines_and_runner.py:382-387'],{'masked_final_select':2 in invalid})

p=proc(['<eos>','def f():\n    return '+('1'*20)+'\n)','x'])
invalid=p.compute_invalid_token_ids([1])
add('invalid_prefix_not_rejected',0 not in invalid,['constrained_decoder.py:477-483'],{'prefix':p.vindex.pieces[1],'eos_allowed':0 not in invalid})

original='def f():\n    return 1\n'
plan=PushdownSplicePlan('python',[FrozenSpan(0,0,0,''),FrozenSpan(1,len(original),len(original),'')],[hole()],len(original),len(original))
assembled,validity=assemble_spliced_artifact(plan,{})
add('missing_hole_output_silently_copies_original',assembled==original and validity.get(0) is True,['constrained_decoder.py:691-703'],{'output':assembled,'validity':validity})
assembled,validity=assemble_spliced_artifact(plan,{0:'def f():\n    return (\n'})
add('invalid_hole_is_returned_with_ignored_validity',validity.get(0) is False,['constrained_decoder.py:694-703','gpu_baselines_and_runner.py:299-300'],{'output':assembled,'validity':validity})

try:
 from scopelock.gpu_baselines_and_runner import LiveHuggingFaceEngine,apply_unified_diff_hunks
 class StubEngine(LiveHuggingFaceEngine):
    def __init__(self):
        self.tokenizer=lambda *args,**kwargs:{'input_ids':np.zeros((1,1),dtype=int)}
        self.mask_callback_counts=[]
    def format_prompt(self,prompt):return prompt
    def generate_raw(self,prompt,max_new_tokens=384,logits_processors=None):
        self.mask_callback_counts=[p.mask_applications for p in logits_processors or []]
        return 'def f():\n    return 1\n',1,1,0.0
 # A minimal tokenizer that also returns prompt arrays.
 class StubTokenizer(Pieces):
    def __call__(self,*args,**kwargs):return {'input_ids':np.zeros((1,1),dtype=int)}
 e=StubEngine();e.tokenizer=StubTokenizer(['<eos>','def f():\n    return 1\n'])
 out,tokens=e.generate_plan_holes(plan,'Authored orchestration fixture')
 add('generation_path_accepts_zero_callback_stub',out==original and e.mask_callback_counts==[0],['gpu_baselines_and_runner.py:196-223','gpu_baselines_and_runner.py:292-300'],{'generator':'explicit_test_stub_not_model','callbacks':e.mask_callback_counts,'returned_source':out,'reported_tokens':tokens})
 patched=apply_unified_diff_hunks('a = 1\nb = 2\n','@@ -1,1 +1,1 @@\n-not the original\n+a = 99')
 add('diff_patcher_ignores_removal_content',patched=='a = 99\nb = 2\n',['gpu_baselines_and_runner.py:137-164'],{'patched':patched})
except ImportError as exc:
 add('runner_probe_dependency_unavailable',False,['gpu_baselines_and_runner.py:12-29'],{'error':str(exc)},'info')

add('rq4_ablation_confounded',True,['gpu_baselines_and_runner.py:411-424','gpu_baselines_and_runner.py:299'],{'no_token_mask_ablation_also_disables_dependency_masks':True,'also_disables_post_generation_sanitizer':True},kind='source_inspection')
add('unequal_generation_budgets_and_omitted_probes',True,['gpu_baselines_and_runner.py:233','gpu_baselines_and_runner.py:292','gpu_baselines_and_runner.py:338-360','gpu_baselines_and_runner.py:419-435'],{'full_regeneration_cap':512,'diff_cap':256,'localized_per_hole_cap':'max(96,min(384,len(original_hole)//2+96))','scopelock_iterations':3,'aggregate_cap':None,'signature_probe_tokens_in_reported_total':False},kind='source_inspection')
add('raw_trace_and_termination_evidence_missing',True,['gpu_baselines_and_runner.py:219-223','gpu_baselines_and_runner.py:293-300','gpu_baselines_and_runner.py:558-594','cells/09.py:120-133'],{'returned_records_omit_raw_prompts':True,'omit_output_token_ids':True,'omit_per_step_mask_counts':True,'failed_call_exceptions_can_abort_campaign_without_terminal_row':True,'no_final_eos_or_accepting_state_check':True},kind='source_inspection')
add('mutable_revision_fallback',True,['gpu_baselines_and_runner.py:38-43','cells/09.py:91-110','cells/09.py:47-49'],{'on_any_revision_load_exception_uses_latest':True,'checkpoint_key_omits_resolved_revision':True},kind='source_inspection')

result={'schema':'scopelock.decoder-audit.v1','evidence_kind':'authored_cpu_probes_and_source_inspection_not_llm_experiment','original_source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'source/scopelock/constrained_decoder.py',ROOT/'source/scopelock/gpu_baselines_and_runner.py']},'verdict':{'actual_inference_time_masking_hook_implemented':True,'sound_generic_python_sql_iac_grammar_constraints':False,'live_pretrained_generation_demonstrated_by_this_audit':False,'rq4_ready':False},'findings':findings,'recommended_fixes':['Fail closed for all-inadmissible states, unknown tokenizer bytes, padded vocabulary and invalid prefixes.','Use a pinned established token-byte grammar engine or explicitly bounded supported grammar; do not label lexical balancing as generic language grammar.','Check every callback/final token and require explicit accepting EOS; reject incomplete or unauthorized holes instead of repairing them silently.','Compare identical prompt/context/aggregate budgets and isolate token masking from dependency masking and assembly processing.','Persist raw per-call prompts, token IDs, masks, terminal failures and resolved immutable identities.']}
(ROOT/'results/decoder_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
