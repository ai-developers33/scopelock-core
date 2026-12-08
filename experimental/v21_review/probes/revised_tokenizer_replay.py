"""Public tokenizer-only replay. No model weights are downloaded or executed."""
import hashlib
import json
from pathlib import Path
import sys
import time
from importlib.metadata import version
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'revised'))
import torch
torch.set_num_threads(1)
from transformers import AutoTokenizer,AutoConfig
from huggingface_hub import snapshot_download
from scopelock.constrained_decoder import EditableHole,TokenConstraintContext,ScopeLockTokenConstraintProcessor
SOURCE_HASHES={p:hashlib.sha256((ROOT/'revised/scopelock'/p).read_bytes()).hexdigest()
               for p in ['constrained_decoder.py','dev_decode.py']}

MODELS=[('qwen7b','Qwen/Qwen2.5-Coder-7B-Instruct','c03e6d358207e414f1eca0bb1891e29f1db0e242'),
('deepseek67b','deepseek-ai/deepseek-coder-6.7b-instruct','e5d64addd26a6a1db0f9b863abf6ee3141936807'),
('qwen3b','Qwen/Qwen2.5-Coder-3B-Instruct','488639f1ff808d1d3d0ba301aef8c11461451ec5')]
ALLOWED=['tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','vocab.json','merges.txt','tokenizer.model','config.json']
results=[]
for name,model_id,revision in MODELS:
 row={'name':name,'model_id':model_id,'revision':revision,'status':'error'};started=time.perf_counter()
 try:
  path=snapshot_download(model_id,revision=revision,allow_patterns=ALLOWED,local_dir=ROOT/'tokenizers'/name)
  tok=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
  config=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
  ctx=TokenConstraintContext(tok,int(config.vocab_size),[int(tok.eos_token_id)])
  original='def f(x):\n    return x\n'
  source='def f(x):\n    return "é中𐍈"\n'
  hole=EditableHole(0,('f',),'python',original,'',required_header_prefix='def f(x):')
  text=json.dumps({'source':source},ensure_ascii=False,separators=(',',':'))
  ids=tok.encode(text,add_special_tokens=False)+[tok.eos_token_id]
  proc=ScopeLockTokenConstraintProcessor(tok,hole,1,context=ctx,model_vocab_size=config.vocab_size)
  prefix=[tok.eos_token_id];partial_utf8_states=0
  for token in ids:
   scores=torch.zeros((1,config.vocab_size));scores[0,-1]=100
   out=proc(torch.tensor([prefix]),scores)
   assert torch.isneginf(out[0,-1]),'padded vocabulary tail not masked'
   assert torch.isfinite(out[0,token]),f'valid authored token {token} was masked'
   data=b''.join(ctx.info.decoded_vocab[t] for t in prefix[1:])
   try:data.decode('utf-8',errors='strict')
   except UnicodeDecodeError:
    partial_utf8_states+=1
    assert torch.isneginf(out[0,tok.eos_token_id]),'EOS admitted during partial UTF8'
   prefix.append(token)
  checked=proc.finalize(ids)
  assert checked['source']==source
  bad=json.dumps({'source':source.replace('def f(x):','def f(y):')},ensure_ascii=False,separators=(',',':'))
  bad_ids=tok.encode(bad,add_special_tokens=False)+[tok.eos_token_id]
  bad_proc=ScopeLockTokenConstraintProcessor(tok,hole,1,context=ctx,model_vocab_size=config.vocab_size)
  prefix=[tok.eos_token_id];blocked=None
  for i,token in enumerate(bad_ids):
   out=bad_proc(torch.tensor([prefix]),torch.zeros((1,config.vocab_size)))
   if torch.isneginf(out[0,token]):blocked={'position':i,'token_id':token};break
   prefix.append(token)
  assert blocked is not None,'changed exact header was not masked'
  row.update(status='passed',vocab_size=config.vocab_size,tokenizer_length=len(tok),mask_callbacks=proc.mask_applications,
   generated_fixture_token_count=len(ids),partial_utf8_states_tested=partial_utf8_states,
   changed_header_blocked=blocked,exact_source_reconstructed=True,
   tokenizer_files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(path).iterdir() if p.is_file() and p.name in ALLOWED})
 except Exception as exc:row.update(error=type(exc).__name__+': '+str(exc))
 row['elapsed_seconds']=time.perf_counter()-started;results.append(row);print(json.dumps(row),flush=True)
receipt={'schema':'scopelock.real-tokenizer-replay.v1','evidence_kind':'authored_token_sequence_CPU_mask_replay_no_model_weights_no_LLM_results',
 'versions':{n:version(n) for n in ['torch','transformers','xgrammar','apache-tvm-ffi']},'results':results,
 'files_sha256':SOURCE_HASHES,
 'source_unchanged_during_probe':SOURCE_HASHES=={p:hashlib.sha256((ROOT/'revised/scopelock'/p).read_bytes()).hexdigest() for p in SOURCE_HASHES}}
(ROOT/'results/revised_tokenizer_replay.json').write_text(json.dumps(receipt,indent=2)+'\n')
raise SystemExit(0 if receipt['source_unchanged_during_probe'] and all(r['status']=='passed' for r in results) else 1)
