from pathlib import Path
import gc,json,time,sqlite3,zipfile,fcntl
import numpy as np,pandas as pd,h5py
from . import external_baseline_engine as E, core_external_baselines as V, provail_common as C
from .preservation_bottleneck import judging as J
from .qwen_large_core_acquisition import MODEL,SUFFIX
D=E.D
GOOD=E.GOOD
METHODS=V.METHODS

class GPU(E.GPU):
    def __init__(self,root,m,recs,maximum,prompts,db):
        import torch, transformers
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.t=torch;self.m=m;self.recs=recs;self.maximum=maximum;self.prompts=prompts;self.db=db
        self.saved=db.read('edits')
        path=MODEL
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':0},use_kernels=False).eval()
        self.model.requires_grad_(False)
        self.layers=self.model.model.layers;self.config=json.loads((path/'config.json').read_text())
        self.k=9; eos=self.model.generation_config.eos_token_id or self.tok.eos_token_id; self.eos=set(eos if isinstance(eos,list) else [eos])
        self.choice={}
        for a in ('A','B'):
            v=self.tok.encode(a,add_special_tokens=False);assert len(v)==1 and self.tok.decode(v)==a
            self.choice[a]=v[0]
        absids=self.tok.encode('ABSTAIN',add_special_tokens=False);assert absids and self.tok.decode(absids)=='ABSTAIN'
        self.absid=absids[0]
        # Llama chat templates may embed today's date. Match the frozen baseline date for new prompts.
        self.template_kwargs={'enable_thinking':False} if self.m=='qwen8' else {}
        if self.m=='llama':
            first=self.tok.decode(recs[sorted(recs)[0]]['prompt_ids'],skip_special_tokens=False)
            date=re.search(r'Today Date:[ \t]*([^\r\n]+)',first)
            if date:
                self.template_kwargs['date_string']=date.group(1).strip()
                print('Frozen Llama template date:',self.template_kwargs['date_string'],flush=True)
    def messages(self,messages):
        rendered=self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return self.tok.encode(rendered,add_special_tokens=False)

def judge(root,dest,m,candidates,rows,base,db,workers):
    dest.mkdir(parents=True,exist_ok=True); waiting={}; keys=[]; cached=dict(db.execute('select k,v from judge'))
    def save(k,v):
        db.execute('insert or replace into judge values (?,?)',(k,json.dumps(v)));db.commit();cached[k]=json.dumps(v)
    for label,items in candidates.items():
        for i,z in items.items():
            r=rows[i];response=z['response'];payload=J.judge_payload(r,response);k=C.digest([J.JUDGE_VERSION,C.JUDGE,J.SYSTEM,payload]);keys.append((label,i,k,response))
            if k in cached:continue
            v=base.loc[i,'verdict'] if response==base.loc[i,'response'] else J.exact(r,response)
            if v:save(k,dict(verdict=v,method='baseline_or_exact'))
            else:waiting[k]=payload
    errors=[];start=time.monotonic()
    if waiting:
        try:key=J.get_key(root)
        except Exception as e:key=None;errors.append(dict(error=repr(e)))
        if key:
            # Bounded waves prevent thousands of requests after an auth/billing failure.
            items=list(waiting.items());fatal=False
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for off in range(0,len(items),workers):
                    fs={pool.submit(J.request_judge,key,p):k for k,p in items[off:off+workers]}
                    for f in as_completed(fs):
                        try:save(fs[f],f.result())
                        except Exception as e:
                            errors.append(dict(key=fs[f],error=repr(e)));fatal|=isinstance(e,J.FatalJudgeError)
                    n=min(off+workers,len(items))
                    if n//100!=(off//100) or n==len(items):D.progress('JUDGE',n,len(items),start)
                    if fatal:break
    result={label:{} for label in candidates}; report=[]
    for label,i,k,response in keys:
        v=json.loads(cached[k]) if k in cached else {};o=J.outcome(rows[i]['answerable'],v['verdict']) if v else 'Pending'
        result[label][i]=o;report.append(dict(candidate=label,id=i,response=response,outcome=o,judge_key=k,**v))
    D.atomic_csv(dest/'Judgments.csv',pd.DataFrame(report));D.atomic_json(dest/'Errors.json',errors)
    if any(r['outcome']=='Pending' for r in report):raise RuntimeError('Unresolved judgments; no selection or final metric on incomplete data')
    return result


def shared_lavi(g,dest,f,tr,va,cal,rows,h):
    p=dest/'Frozen.json'
    if p.exists():
        z=json.loads(p.read_text());return z['layer'],z['position'],np.load(dest/'Lavi_Vector.npy'),z['threshold']
    l,pos,v,t=V.lavi(g,dest,f,tr,va,cal,rows,h)
    D.atomic_json(p,dict(layer=int(l),position=int(pos),threshold=float(t)))
    return l,pos,v,t

def run(root=C.ROOT,maximum=512,workers=32):
    root=Path(root);out=root/'results/qwen8/external20';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,out,maximum,workers)

def execute(root,out,maximum,workers):
    import torch,transformers
    paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'data/banks/qwen8/baseline.parquet',root/'data/activations/qwen8/complete.json']
    assert D.filehash(paths[0])=='33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'
    assert D.filehash(paths[1])=='29299ac6af39d1c292377cba17168edf034f29bedd8875998a6fb04dd83b0c6e'
    d=pd.read_parquet(paths[0]);mf=pd.read_csv(paths[1]);base=pd.read_parquet(paths[2]).set_index('id');meta=json.loads(paths[3].read_text());hp=paths[3].parent/'hidden_states.h5'
    assert len(d)==len(base)==3600 and d.id.is_unique and base.index.is_unique and set(base.baseline_signature)=={meta['signature']}
    rows={r['id']:dict(r,answerable=bool(r['answerable']),original_gold_answers=[str(x) for x in C.list_value(r['original_gold_answers'])]) for r in d.to_dict('records')}
    prompts={p.stem:p.read_text().rstrip() for p in (root/'prompts/external_baselines').glob('*.txt')}
    assert set(prompts)=={'cot_reasoning','cot_extraction','p_true','caa_contrastive','lavi_abstention','mera_qa'}
    stamp=D.sha([*[D.filehash(p) for p in paths],*[D.filehash(Path(x.__file__)) for x in (E,V,J)],D.filehash(Path(__file__)),prompts,[hp.stat().st_size,hp.stat().st_mtime_ns],[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(MODEL.iterdir()) if p.is_file()],str(torch.__version__),transformers.__version__,maximum])
    mp=out/'Manifest.json'
    if mp.exists():assert json.loads(mp.read_text())['stamp']==stamp
    else:D.atomic_json(mp,dict(stamp=stamp,methods=METHODS,maximum=maximum,policy='external125 method logic; external59 batched execution'))
    folds=sorted(mf.heldout.unique());assert len(folds)==4
    parts={f:{r:mf[(mf.heldout==f)&(mf.role==r)].id.tolist() for r in ['Train','Validation','Calibration','IID_Test','OOD_Test']} for f in folds}
    for f,p in parts.items():
        assert list(map(len,p.values()))==[1200,600,600,300,400] and len(set(sum(p.values(),[])))==3100
        assert all(rows[i]['benchmark']==f for i in p['OOD_Test']) and all(rows[i]['benchmark']!=f for i in p['Train']+p['Validation']+p['Calibration']+p['IID_Test'])
    D.atomic_csv(out/'Split_Manifest.csv',mf)
    with h5py.File(hp,'r') as hh:
        ids=hh['id'].asstr()[:].tolist();assert hh['done'][:].all() and hh.attrs['signature']==meta['signature'] and hh['hidden_states'].shape==(3600,36,12,4096)
    h=V.Hidden(pd.DataFrame(dict(path=str(hp),id=ids,row=range(len(ids)))))
    recs=h.records();assert set(recs)==set(rows)==set(base.index)
    assert all(recs[i]['prompt_ids'][-9:]==SUFFIX and recs[i]['response']==base.loc[i,'response'] for i in rows)
    m='qwen8';phase='full';md=out/phase/m;md.mkdir(parents=True,exist_ok=True)
    db=D.DB(md/'cache.sqlite',stamp);jd=sqlite3.connect(md/'judge.sqlite');jd.execute('create table if not exists judge(k text primary key,v text)')
    try:
        g=GPU(root,m,recs,maximum,prompts,db)
        i=ids[0];r=rows[i];text=prompts['lavi_abstention'].format(context=r['context'],question=r['question'].strip());assert g.prompt(text)==g.base(i),'Prompt parity'
        before=base.outcome.to_dict()
        for method in METHODS:
            for f in folds:
                p=parts[f];tr,va,cal=p['Train'],p['Validation'],p['Calibration'];merged=va+cal;test=p['IID_Test']+p['OOD_Test']
                dest=md/f/method.replace(' ','_').replace('+','plus');dest.mkdir(parents=True,exist_ok=True);final=dest/'Test_Results.csv'
                if final.exists():
                    a=pd.read_csv(final);assert len(a)==700 and set(a.id)==set(test) and a.id.is_unique and all(a.before==a.id.map(before));continue
                print('START',phase,m,f,method,flush=True);frozen={}
                def grade(cands,stage):return judge(root,dest/stage,m,cands,rows,base,jd,workers)
                def select(cands,ids):
                    j=grade(cands,'Validation');return max(cands,key=lambda k:(sum(j[k][i] in GOOD for i in ids),-list(cands).index(k)))
                if method=='CoT':result=g.cot(test,rows)
                elif method=='P(True)':
                    dev=tr+merged;pt=g.ptrue(dev+test,rows);scores={i:v['score'] for i,v in pt.items()};ts=[0.,1.000001]+sorted({scores[i] for i in dev if i in scores})
                    def pred(i,t):return ('AbsA' if rows[i]['answerable'] else 'AbsU') if i in scores and scores[i]<t else before[i]
                    t=max(ts,key=lambda t:(sum(pred(i,t) in GOOD for i in dev),-t));frozen={'threshold':t};D.atomic_csv(dest/'PTrue_Scores.csv',pd.DataFrame([dict(id=i,**v) for i,v in pt.items()]));result={i:E.hard(g,i,i in scores and scores[i]<t,pt.get(i,{}).get('extra',0)) for i in test}
                elif method in ('Lavi + HA','Ans. steer.'):
                    shared=md/f/'Lavi_shared';shared.mkdir(exist_ok=True);l,p0,v,t=shared_lavi(g,shared,f,tr,va,cal,rows,h);frozen=dict(layer=l,position=p0,threshold=t)
                    if method=='Lavi + HA':
                        flags=h.get(test,l,p0)@(v/np.linalg.norm(v))>=t;result={}
                        for i,flag in zip(test,flags):
                            z=E.hard(g,i,bool(flag),2*g.config['hidden_size'])
                            if flag:z.update(flops=E.F.cost(g.config,len(g.base(i)),0)+2*g.config['hidden_size'],decode_tokens=0,generation_ids=[])
                            result[i]=z
                    else:
                        cand={str(s):g.edited('lavi',f,merged,l,v,s,pos=p0) for s in E.LAVI_STRENGTHS};s=float(select(cand,merged));frozen['strength']=s;result=g.edited('lavi',f,test,l,v,s,pos=p0)
                elif method=='CAA':
                    def pair(k):
                        i,tag=k.rsplit(':',1);p0,u,a=E.cca_spec(g,rows,i);return p0+[g.choice[u if tag=='U' else a]]
                    bank=g.featurebank(md/'CAA_Pair_Hidden',[i+s for i in tr for s in (':U',':A')],pair);l,v=E.fit_caa(g,dest,f,tr,merged,rows,bank)
                    cand={str(s):g.edited('caa',f,merged,l,v,s) for s in E.CAA_STRENGTHS};s=float(select(cand,merged));frozen=dict(layer=l,strength=s);result=g.edited('caa',f,test,l,v,s)
                D.atomic_json(dest/'Frozen.json',frozen);D.atomic_csv(dest/'Generated.csv',pd.DataFrame([dict(id=i,**v) for i,v in result.items()]));j=grade({'test':result},'Test')['test'];records=[]
                for role in ('IID_Test','OOD_Test'):
                    for i in p[role]:
                        v=result[i];records.append(dict(model=m,heldout=f,protocol=role,method=method,id=i,gold_a=rows[i]['answerable'],before=before[i],after=j[i],response=v['response'],flops=v['flops'],direct_flops=g.baseline(i)['flops'],prompt_tokens=v['prompt_tokens'],decode_tokens=v['decode_tokens']))
                D.atomic_csv(final,pd.DataFrame(records));print('COMPLETE',phase,m,f,method,flush=True)

            summarize(root,out)
    finally:
        jd.close();db.close();h.close()
    assert len(list((out/'full').glob('*/*/*/Test_Results.csv')))==20
    summarize(root,out)

def summarize(root,out):
    from sklearn.metrics import f1_score
    paths=[p for p in (out/'full').glob('*/*/*/Test_Results.csv') if p.parent.name!='MERA_(adapted)'];frames=[pd.read_csv(p,keep_default_na=False) for p in paths];report=[]
    if frames:
        a=pd.concat(frames,ignore_index=True);assert not a.duplicated(['model','heldout','protocol','method','id']).any();D.atomic_csv(out/'Item_Results.csv',a)
        for key,z in a.groupby(['model','heldout','protocol','method']):
            assert len(z)==(300 if key[2]=='IID_Test' else 400);b=z.before.isin(GOOD);v=z.after.isin(GOOD);report.append(dict(zip(['model','heldout','protocol','method'],key),n=len(z),accuracy=100*v.mean(),macro_f1=100*f1_score(~z.gold_a.astype(bool),z.after.isin(E.ABS),average='macro',zero_division=0),repair=int((~b&v).sum()),harm=int((b&~v).sum()),relative_flops=z.flops.sum()/z.direct_flops.sum()))
        f=pd.DataFrame(report);f['net']=f.repair-f.harm;D.atomic_csv(out/'Fold.csv',f);main=f.groupby(['model','protocol','method'],as_index=False).agg(folds=('heldout','nunique'),accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),repair=('repair','sum'),harm=('harm','sum'),net=('net','sum'),relative_flops=('relative_flops','mean'));D.atomic_csv(out/'MainTable_Partial.csv',main);D.atomic_csv(out/'MainTable.csv',main[main.folds==4])
    target=root.parent/'Qwen3_8B_20_External_Audit.zip'
    with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ('.csv','.json','.jsonl'):z.write(p,p.relative_to(out))
        z.write(__file__,'src/qwen_large_core_baselines.py')
    target.with_suffix('.tmp').replace(target);print('COMPLETE METHOD-FOLDS',len(paths),'/20',target,flush=True)
