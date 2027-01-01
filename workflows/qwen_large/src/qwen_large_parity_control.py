import gc,json,time,sqlite3,zipfile,fcntl,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import numpy as np,pandas as pd,h5py
from . import provail_common as C,hidden_state_acquisition as A
from .provail_scope_core import scopes,contrast
from .provail_pilot_design import delta
from .qwen_large_core_acquisition import MODEL, SUFFIX
from .preservation_bottleneck import judging as J
S=scopes(9); strengths=(.15,.25,.35,.45,.55); good={'CorrectA','AbsU'}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def run(root=C.ROOT):
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
 root=Path(root); prev=root/'results/qwen8/bidirectional19'; out=root/'results/qwen8/parity19a';out.mkdir(parents=True,exist_ok=True)
 d=pd.read_parquet(root/'data/splits98/Dataset.parquet').set_index('id',drop=False)
 plan=pd.read_csv(prev/'Plan.csv').to_dict('records'); recs={}
 with h5py.File(root/'data/activations/qwen8/hidden_states.h5','r') as h:
  for rid,r in zip(h['id'].asstr()[:],h['records'].asstr()[:]):
   if rid in set(d.index):recs[rid]=json.loads(r)
 plan.sort(key=lambda r:(len(recs[r['id']]['prompt_ids']),r['layer']))
 mixed=plan[:4];recs={r['id']:recs[r['id']] for r in mixed};edits={}
 with np.load(prev/'Directions.npz') as bank:
  for r in mixed:
   f,l,scope,a=r['heldout'],r['layer'],r['scope'],r['strength'];pos=S[scope];edits[f,l,scope,a]=(pos,delta(bank[f'{f}_{l}_v'],bank[f'{f}_{l}_n'],[p+12 for p in pos],1,a))
 tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True);tok.padding_side='left'
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 mod=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False).eval();mod.requires_grad_(False)
 assert len(mod.model.layers)==36 and mod.config.hidden_size==4096
 eos=mod.generation_config.eos_token_id or tok.eos_token_id;es=set(eos if isinstance(eos,list) else [eos]);cfg=GenerationConfig(do_sample=False,max_new_tokens=64,use_cache=True,eos_token_id=eos,pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id)
 for rid,r in recs.items():
  text=C.user_content(d.loc[rid].to_dict());render=tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,add_generation_prompt=True,enable_thinking=False);assert tok(render,add_special_tokens=False)['input_ids']==r['prompt_ids']
 def gen(batch,zero=False,plain=False):
  inp=tok.pad({'input_ids':[recs[r['id']]['prompt_ids'] for r in batch]},padding=True,return_tensors='pt').to('cuda');n=inp.input_ids.shape[1];hooks=[];seen=set();groups={}
  for i,r in enumerate(batch):
   pos,dd=edits[r['heldout'],r['layer'],r['scope'],r['strength']];groups.setdefault(r['layer'],[]).append((i,pos,dd))
  def hook(l):
   def fn(m,a,o):
    if l in seen:return o
    seen.add(l);h=o[0] if isinstance(o,tuple) else o;assert h.shape[1]==n
    if zero:return o
    for i,pos,dd in groups[l]:
     p=[n+j for j in pos];h[i,p]=(h[i,p].float()+torch.as_tensor(dd,device=h.device)).to(h.dtype)
    return o
   return fn
  try:
   if not plain:
    for l in groups:hooks.append(mod.model.layers[l].register_forward_hook(hook(l)))
   with torch.inference_mode():y=mod.generate(**inp,generation_config=cfg,logits_to_keep=1)
  finally:
   for h in hooks:h.remove()
  if not plain:assert seen==set(groups)
  return [A.trim_generated(g,es) for g in y[:,n:].cpu().tolist()]

 single=[gen([r])[0] for r in mixed];bat=gen(mixed)
 old=pd.read_csv(prev/'Judgments.csv',keep_default_na=False).set_index('key'); rows=[]
 for r,x,y in zip(mixed,single,bat):
  row=d.loc[r['id']].to_dict();row['original_gold_answers']=[str(v) for v in C.list_value(row['original_gold_answers'])]; prior=old.loc[r['key']]; result=dict(r,token_equal=x==y,original_response=prior.response,original_correct=bool(prior.correct))
  for name,seq in [('single',x),('batch',y)]:
   response=tok.decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False);result[name+'_response']=response
   if response==prior.response:v=prior.verdict
   else:
    v=J.exact(row,response)
    if not v:v=J.request_judge(J.get_key(root),J.judge_payload(row,response))['verdict']
   result[name+'_correct']=J.outcome(bool(row['answerable']),v) in good
  result['semantic_equal']=result['single_correct']==result['batch_correct']==result['original_correct'];rows.append(result)
 pd.DataFrame(rows).to_csv(out/'Parity_Recheck.csv',index=False)
 p=pd.read_csv(prev/'Oracle_Predictions.csv'); keys=['heldout','id','role','answerable']; w=p.pivot(index=keys,columns='method',values='correct').reset_index();w['delta']=w.Bidirectional_matched.astype(int)-w.Abstention_matched.astype(int)
 rng=np.random.default_rng(42); stats=[]
 for role,g in w.groupby('role'):
  g=g.assign(benchmark=g.id.map(d.benchmark));clusters=g.groupby(['benchmark','answerable','id']).delta.agg(['sum','count']).reset_index(); boot=np.zeros(10000);den=np.zeros(10000)
  for _,c in clusters.groupby(['benchmark','answerable']):
   ix=rng.integers(0,len(c),size=(10000,len(c)));boot+=c['sum'].to_numpy()[ix].sum(1);den+=c['count'].to_numpy()[ix].sum(1)
  lo,hi=np.quantile(100*boot/den,[.025,.975]);stats.append(dict(role=role,n=len(g),gain_pp=100*g.delta.mean(),ci_low=lo,ci_high=hi,positive=int((g.delta==1).sum()),negative=int((g.delta==-1).sum())))
 pd.DataFrame(stats).to_csv(out/'Oracle_Gain_CI.csv',index=False);print(pd.DataFrame(stats));print(pd.DataFrame(rows)[['id','token_equal','semantic_equal']])
 archive=root.parent/'Qwen3_8B_19A_Parity_Audit.zip'
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.glob('*.csv'):z.write(p,p.name)
  z.write(__file__,'src/qwen_large_parity_control.py')
 print('COMPLETE',archive)
