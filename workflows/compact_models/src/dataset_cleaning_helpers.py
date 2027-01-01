"""Independent steering development set; never modifies original data."""
import hashlib, html, json, random, re
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
import pandas as pd
from tokenizers import Tokenizer
from sklearn.model_selection import StratifiedGroupKFold
from . import provail_acquisition as A

def norm(x): return ' '.join(html.unescape(str(x)).replace('_',' ').casefold().split())
def sha(x): return hashlib.sha256(x.encode()).hexdigest()
def keys(r): return {'question:'+sha(norm(r['question'])), 'context:'+sha(norm(r['context'])), 'source:'+r['benchmark']+':'+str(r['source_id']), *r['source_context_ids']}
class HTMLText(HTMLParser):
 def __init__(self): super().__init__(); self.parts=[]; self.skip=0
 def handle_starttag(self,tag,attrs):
  if tag in ('head','script','style'): self.skip+=1
 def handle_endtag(self,tag):
  if tag in ('head','script','style'): self.skip=max(0,self.skip-1)
 def handle_data(self,data):
  if not self.skip: self.parts.append(data)
def raw(p):
 if p.suffix=='.parquet': yield from pd.read_parquet(p).to_dict('records')
 elif p.suffix=='.jsonl':
  with p.open() as f:
   for line in f:
    if line.strip(): yield json.loads(line)
def refs(x):
 if hasattr(x,'tolist'): x=x.tolist()
 if isinstance(x,str): return [x] if x.strip() else []
 if isinstance(x,(list,tuple)): return [v for v in x if isinstance(v,str) and v.strip()]
 if x is None: return []
 raise ValueError(f'Unexpected answer field: {type(x).__name__}')
def build(root=A.ROOT):
 root=Path(root); out=root/'data/steering87'; out.mkdir(parents=True,exist_ok=True)
 old=pd.read_parquet(root/'data/splits/Final_Dataset.parquet'); assert len(old)==2000
 blocked=set().union(*(keys(r) for r in old.to_dict('records')))
 toks={k:Tokenizer.from_file('/root/rlads_models/'+v[0]+'/tokenizer.json') for k,v in A.MODELS.items()}
 from transformers import AutoTokenizer,AutoConfig
 tok=AutoTokenizer.from_pretrained('/root/rlads_models/'+A.MODELS['llama'][0],local_files_only=True,use_fast=True)
 maxpos=AutoConfig.from_pretrained('/root/rlads_models/'+A.MODELS['llama'][0],local_files_only=True).max_position_embeddings
 counts=Counter(); chosen=[]
 def candidate(ds,r,p,names=None):
  sid=str(r['question_id'] if ds=='repliqa' else r['id']); q=r['question']; sk=[]
  if ds=='squad2': g=refs(r['answers']['text']); a=bool(g); c=r['context']; sk=['wiki:'+norm(r['title'])]
  elif ds=='repliqa': g=refs(r['answer']); a=r['answer'].strip()!='The answer is not found in the document.'; c=r['document_extracted']; sk=['repliqa:'+str(r['document_id'])]
  elif ds=='musique': a=bool(r['answerable']); g=refs(r['answer'])+refs(r['answer_aliases']); c='\n\n'.join(p['title']+'\n'+p['paragraph_text'] for p in r['paragraphs'])
  else:
   q=q['text']; sk=['wiki:'+norm(r['document']['title'])]; ann=r['annotations']; g=[]
   for sa,yn in zip(ann['short_answers'],ann['yes_no_answer']):
    if yn>=0:
     v=names[yn].upper()
     if v in ('YES','NO'): g.append(v)
    elif sa['text']: g.append(' '.join(sa['text']))
   if len(g)>=2: a=True
   elif not g and all(x['candidate_index']==-1 for x in ann['long_answer']) and all(x==-1 for x in ann['yes_no_answer']): a=False
   else: return
   parser=HTMLText(); parser.feed(r['document']['html']); c=' '.join(' '.join(parser.parts).split())
   if not c or max(len(t.encode(c,add_special_tokens=False).ids) for t in toks.values())>4096: return
  x=dict(id=ds+'_new87_'+sha(json.dumps([q,c],ensure_ascii=False)),benchmark=ds,source_id=sid,source_file=p,question=q,context=c,answerable=a,original_gold_answers=g,source_context_ids=sk,context_id=sha(norm(c)))
  if keys(x)&blocked: counts[ds+'_old_overlap']+=1; return
  for v in (g if a else ['ABSTAIN']):
   if all(0<len(t.encode(v,add_special_tokens=False).ids)<=10 for t in toks.values()): x['gold_answer']=v; break
  else: return
  try: A.prepare_one(tok,x,'llama',5,maxpos)
  except (AssertionError,ValueError): counts[ds+'_prompt_ineligible']+=1; return
  return x
 from concurrent.futures import ThreadPoolExecutor
 import traceback
 def collect(ds):
  pools={True:[],False:[]}; seen=set(); raw_seen=set(); errors=[]
  folder=root/'data/raw'/ds
  def add(r,p,names=None):
   sid=str(r.get('question_id',r.get('id')))
   if sid in raw_seen: return False
   raw_seen.add(sid)
   x=candidate(ds,r,p,names)
   if x is None or x['id'] in seen: return False
   seen.add(x['id']); pools[x['answerable']].append(x); return True
  def sizes(): return {str(k):len({norm(x['question']) for x in v}) for k,v in pools.items()}
  def ready(): return min(sizes().values())>=300
  names=None; stream=None
  if ds=='nq':
   from datasets import load_dataset
   stream=load_dataset('google-research-datasets/natural_questions',split='validation',streaming=True)
   f=stream.features['annotations']; f=getattr(f,'feature',f); f=f['yes_no_answer']
   while hasattr(f,'feature'): f=f.feature
   names=f.names
  for p in sorted(folder.iterdir()):
   if p.suffix not in ('.parquet','.jsonl'): continue
   for i,r in enumerate(raw(p)):
    add(r,p.name,names)
    if i%1000==0: print('[LOCAL]',ds,p.name,i,sizes(),flush=True)
  local=sizes(); print('[LOCAL COMPLETE]',ds,local,flush=True)
  if min(local.values())<250:
   try:
    if ds=='squad2':
     from datasets import load_dataset
     stream=load_dataset('rajpurkar/squad_v2',split='train',streaming=True)
    elif ds=='musique':
     # Official full dataset archive, supplied via environment if not already cached.
     import os, shutil, urllib.request, zipfile
     archive=folder/'musique_official.zip'; target=folder/'musique_full_v1.0_train.jsonl'
     if not target.exists():
      url=os.environ.get('MUSIQUE_FULL_ARCHIVE_URL')
      if not archive.exists():
       if not url: raise RuntimeError('Set MUSIQUE_FULL_ARCHIVE_URL to the official MuSiQue full archive download URL, or place musique_official.zip in data/raw/musique')
       tmp=archive.with_suffix('.part'); urllib.request.urlretrieve(url,tmp); tmp.replace(archive)
      with zipfile.ZipFile(archive) as zz:
       matches=[n for n in zz.namelist() if n.endswith('/musique_full_v1.0_train.jsonl') or n=='musique_full_v1.0_train.jsonl']
       if len(matches)!=1: raise RuntimeError('Official full train JSONL not uniquely found')
       tmp=target.with_suffix('.part')
       with zz.open(matches[0]) as inp,tmp.open('wb') as dst: shutil.copyfileobj(inp,dst)
       tmp.replace(target)
     stream=raw(target)
    elif ds=='repliqa':
     raise RuntimeError('All five local RepLiQA splits scanned; no additional verified source configured')
    if stream is not None:
     dest=folder/'steering87_additional.jsonl'
     with dest.open('a',encoding='utf-8') as f:
      for i,r in enumerate(stream):
       if add(r,dest.name,names):
        f.write(json.dumps(r,ensure_ascii=False)+'\n'); f.flush()
       if i%100==0: print('[ADDITIONAL]',ds,i,sizes(),flush=True)
       if ready(): break
   except Exception as e:
    errors.append(repr(e)); print('[DOWNLOAD ERROR]',ds,repr(e),flush=True)
  return ds,pools,dict(local=local,available=sizes(),errors=errors)
 # All local scans finish before final selection. Workers share only read-only old keys.
 with ThreadPoolExecutor(max_workers=4) as ex:
  collected=list(ex.map(collect,A.BENCHMARKS))
 reports={ds:report for ds,pools,report in collected}
 (out/'Raw_Audit.json').write_text(json.dumps(reports,indent=2))
 for ds,pools,report in collected:
  rng=random.Random(87)
  for a,pool in pools.items():
   counts[f'{ds}_{a}_eligible']=len(pool)
   rng.shuffle(pool); n=0; local=set()
   for x in pool:
    # Unique question/source within selected set; shared documents grouped below.
    kk={k for k in keys(x) if k.startswith(('question:','source:'))}
    if kk&local or kk&blocked: continue
    chosen.append(x); local.update(kk); n+=1
    if n==250: break
   blocked.update(local); counts[f'{ds}_{a}_selected']=n
  print(ds,dict(counts),flush=True)
 (out/'Selection_Audit.json').write_text(json.dumps(dict(counts=counts,n=len(chosen)),indent=2))
 if len(chosen)!=2000:
  raise RuntimeError(f'Insufficient eligible unique rows: {dict(counts)}; see Raw_Audit.json and Selection_Audit.json')
 d=pd.DataFrame(chosen); assert d.id.is_unique
 parent=list(range(len(d))); owners={}
 def find(i):
  while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
  return i
 for i,r in enumerate(chosen):
  for k in keys(r):
   if k in owners: parent[find(i)]=find(owners[k])
   else: owners[k]=i
 d['group_id']=[f'NEW87_G{find(i):05d}' for i in range(len(d))]; d['stratum']=d.benchmark+'_'+d.answerable.astype(str)
 target=d.stratum.value_counts()/4; best=None
 for seed in range(87,117):
  for tr,va in StratifiedGroupKFold(4,shuffle=True,random_state=seed).split(d,d.stratum,d.group_id):
   score=(((d.iloc[va].stratum.value_counts().reindex(target.index,fill_value=0)-target)**2)/target).sum()
   if best is None or score<best[0]: best=(score,tr,va)
 d['split']='Train'; d.loc[best[2],'split']='Validation'; d['cv_fold']=1; d.loc[best[2],'cv_fold']=2
 assert d.groupby('group_id').split.nunique().max()==1
 oldkeys=set().union(*(keys(r) for r in old.to_dict('records'))); assert not any(keys(r)&oldkeys for r in chosen)
 d.to_parquet(out/'Dataset.parquet',index=False); d.to_csv(out/'Review.csv',index=False)
 (out/'Audit.json').write_text(json.dumps(dict(counts=counts,n=len(d),old_overlap=0,split=d.groupby(['benchmark','answerable','split']).size().to_string()),indent=2))
 print(d.groupby(['benchmark','answerable','split']).size(),flush=True)
 if len(d)!=2000: print('WARNING: insufficient eligible rows; no automatic relaxation. Review counts before acquisition.',flush=True)
 return d

def acquire(root=A.ROOT):
 root=Path(root); path=root/'data/steering87/Dataset.parquet'; d=pd.read_parquet(path)
 assert len(d)==2000 and (d.groupby(['benchmark','answerable']).size()==250).all(), 'Review insufficient data before acquisition'
 rows=d.sort_values('id').to_dict('records')
 for r in rows: r['original_gold_answers']=A.list_value(r['original_gold_answers'])
 # Isolated module namespace: original loader and files unchanged.
 import types
 mod=types.ModuleType(A.__name__+'_new87'); mod.__package__=A.__package__; exec(compile(Path(A.__file__).read_text(),A.__file__,'exec'),mod.__dict__)
 mod.load_rows=lambda *args,**kwargs: rows
 mod.run_acquisition(root=root,dataset_path=path,output_dir=root/'results/steering87_baseline',models=('llama',))
