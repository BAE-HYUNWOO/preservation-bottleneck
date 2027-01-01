"""Source-only external baselines, resumable acquisition + semantic evaluation."""
from pathlib import Path
import gc, json, time, traceback, zipfile, fcntl, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_curve
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from . import baseline_action_engine as A
from . import provail_common as C
from . import core_token_costs as F
from .provail_detector_joint import partitions
from .provail_acquisition import pad, trim_generated

D=A.D
METHODS=('CoT','P(True)','CAA','Lavi + HA','Ans. steer.','MERA (adapted)')
GOOD={'CorrectA','AbsU'}
ABS={'AbsA','AbsU'}
CAA_STRENGTHS=(0.,.5,1.,2.,-1.)
LAVI_STRENGTHS=(0.,.5,1.,2.,-.5,-1.,-2.)
ALPHAS=(.2,.4,.6,.8)
DELTA=.01
SEED=59

def pick(ids, rows, n=4):
    cells={}
    for i in ids:
        r=rows[i];cells.setdefault((r['benchmark'],r['answerable']),[]).append(i)
    vals=[]
    for k,cell in sorted(cells.items()):
        vals+=sorted(cell,key=lambda i:D.sha([SEED,i]))[:n]
    return vals

def utility_select(before,candidates):
    """Validation only. Ties favor earlier candidates (no-op first)."""
    return max(range(len(candidates)),key=lambda j:(np.mean(np.isin(candidates[j],list(GOOD))),-j))

def safe_alpha(before,candidates):
    # Reproduce the published cutoff (Eq. 9); no claim of a guarantee under OOD.
    cutoff=float(np.sqrt(np.log(2*len(candidates)/DELTA)/(2*len(before))))
    gains=[float(np.mean(np.isin(x,list(GOOD)))-np.mean(np.isin(before,list(GOOD)))) for x in candidates]
    valid=[j for j,g in enumerate(gains) if g>cutoff]
    return (max(valid,key=lambda j:(gains[j],-j)) if valid else None),gains,cutoff

def roc_threshold(y,s):
    f,t,th=roc_curve(y,s)
    j=int(np.argmin(f*f+(1-t)**2))
    return float(th[j]) if np.isfinite(th[j]) else float(np.max(s))+1.0

class GPU:
    def __init__(self,root,m,recs,maximum,prompts,db):
        import torch, transformers
        from transformers import AutoTokenizer,AutoModelForCausalLM
        assert transformers.__version__=='4.57.3'
        self.t=torch;self.m=m;self.recs=recs;self.maximum=maximum;self.prompts=prompts;self.db=db
        self.saved=db.read('edits')
        path=Path('/root/rlads_models')/C.MODELS[m][0]
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
        if self.tok.pad_token_id is None:self.tok.pad_token=self.tok.eos_token
        self.model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda')
        self.model.requires_grad_(False);self.engine=A.Engine(self.model,self.tok)
        self.layers=self.model.model.layers;self.config=json.loads((path/'config.json').read_text())
        self.k=C.MODELS[m][3];self.eos=self.engine.eos
        self.choice={}
        for a in ('A','B'):
            v=self.tok.encode(a,add_special_tokens=False);assert len(v)==1 and self.tok.decode(v)==a
            self.choice[a]=v[0]
        absids=self.tok.encode('ABSTAIN',add_special_tokens=False);assert absids and self.tok.decode(absids)=='ABSTAIN'
        self.absid=absids[0]
        # Llama chat templates may embed today's date. Match the frozen baseline date for new prompts.
        self.template_kwargs={'enable_thinking':False} if self.m=='qwen' else {}
        if self.m=='llama':
            first=self.tok.decode(recs[sorted(recs)[0]]['prompt_ids'],skip_special_tokens=False)
            date=re.search(r'Today Date:[ \t]*([^\r\n]+)',first)
            if date:
                self.template_kwargs['date_string']=date.group(1).strip()
                print('Frozen Llama template date:',self.template_kwargs['date_string'],flush=True)
    def messages(self,messages):
        return list(self.tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,**self.template_kwargs))
    def prompt(self,txt):
        return self.messages([{'role':'user','content':txt}])
    def clean(self):
        gc.collect();self.t.cuda.empty_cache()
    def adapt(self,label,jobs,fn,cache=True,check=True):
        # Cache keys bind prompt, stage, fold and selected parameters via caller.
        pending=[j for j in jobs if not cache or j['key'] not in self.saved]
        pending.sort(key=lambda j:len(j['p']))
        if not pending:return [self.saved[j['key']] for j in jobs]
        initial=len(pending);ctl=A.PilotBatch(initial=min(8,self.maximum),maximum=self.maximum);i=0;start=time.monotonic()
        # BF16 batched greedy need not be bitwise identical to singleton greedy.
        # Use the same batched policy for all candidates; never globally fall back on token mismatch.
        print('BATCHED',label,'initial=',ctl.cap,'maximum=',self.maximum,flush=True)
        vals={}
        while i<len(pending):
            batch=pending[i:i+ctl.cap]
            try:
                out=fn(batch);assert len(out)==len(batch)
            except self.t.cuda.OutOfMemoryError:
                self.clean()
                if len(batch)==1:raise
                ctl.oom(len(batch));continue
            pairs=[(j['key'],v) for j,v in zip(batch,out)]
            if cache:self.db.commit(pairs,[]);self.saved.update(pairs)
            else:vals.update(pairs)
            i+=len(batch);ctl.success(len(batch))
            if i==initial or i%100<len(batch):D.progress(label,i,initial,start,0,f'batch={len(batch)} cap={ctl.cap}')
        return [(self.saved if cache else vals)[j['key']] for j in jobs]
    def inputs(self,b):
        t=self.t
        for j in b:assert len(j['p'])+int(j.get('limit',0))<=self.model.config.max_position_embeddings
        return pad([j['p'] for j in b],self.tok.pad_token_id,True,t)
    def hooks(self,b,width):
        """Per-row layer/position/strength; generated positions for CAA, last+decode for MERA."""
        t=self.t;handles=[]
        for layer in sorted({j['layer'] for j in b if j.get('kind')}):
            group=[(i,j) for i,j in enumerate(b) if j.get('kind') and j['layer']==layer]
            kind=group[0][1]['kind'];assert all(j['kind']==kind for _,j in group)
            module=self.layers[layer].post_attention_layernorm if kind=='mera' else self.layers[layer]
            def make(group,kind):
                fired=False
                ii=t.tensor([i for i,j in group],device='cuda')
                vv=t.tensor(np.stack([j['v'] for i,j in group]),device='cuda',dtype=t.float32)
                strength=t.tensor([j.get('s',0.) for i,j in group],device='cuda',dtype=t.float32)
                if kind=='mera':
                    bias=t.tensor([j['b'] for i,j in group],device='cuda',dtype=t.float32)
                    den=vv.square().sum(-1).clamp_min(1e-12)
                def hook(mod,args,out):
                    nonlocal fired
                    z=out[0] if isinstance(out,tuple) else out
                    if kind=='lavi' and fired:return out
                    z=z.clone()
                    if kind=='lavi':
                        pp=t.tensor([width+j['pos'] for i,j in group],device='cuda')
                        z[ii,pp]=(z[ii,pp].float()+strength[:,None]*vv).to(z.dtype)
                    elif kind=='caa':
                        # All assistant-template positions and subsequently generated tokens.
                        sl=slice(-self.k,None) if not fired else slice(None)
                        z[ii,sl]=(z[ii,sl].float()+strength[:,None,None]*vv[:,None,:]).to(z.dtype)
                    elif kind=='mera':
                        x=z[ii,-1].float();pred=(x*vv).sum(-1)+bias
                        amount=(pred-strength).clamp_min(0)/den
                        z[ii,-1]=(x-amount[:,None]*vv).to(z.dtype)
                    fired=True
                    return (z,*out[1:]) if isinstance(out,tuple) else z
                return hook
            handles.append(module.register_forward_hook(make(group,kind)))
        return handles
    def gen(self,b):
        from transformers import GenerationConfig
        t=self.t;ids,mask=self.inputs(b);width=ids.shape[1];limit=b[0].get('limit',64)
        assert all(j.get('limit',64)==limit for j in b)
        handles=self.hooks(b,width)
        try:
            cfg=GenerationConfig(do_sample=False,max_new_tokens=limit,use_cache=True,eos_token_id=list(self.eos),pad_token_id=self.tok.pad_token_id,bos_token_id=self.tok.bos_token_id)
            with t.inference_mode():g=self.model.generate(input_ids=ids,attention_mask=mask,generation_config=cfg,do_sample=False,use_model_defaults=False,logits_to_keep=1)[:,width:].cpu().tolist()
        finally:
            for h in handles:h.remove()
        out=[]
        for j,seq in zip(b,g):
            seq=trim_generated(seq,self.eos)
            out.append(dict(response=self.tok.decode(seq,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=seq,flops=F.cost(self.config,len(j['p']),len(seq)),prompt_tokens=len(j['p']),decode_tokens=len(seq)))
        return out
    def scores(self,b):
        t=self.t;ids,mask=self.inputs(b);handles=self.hooks(b,ids.shape[1])
        try:
            with t.inference_mode():
                z=self.model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False,logits_to_keep=1,return_dict=True).logits[:,0].float()
                lp=z[:,self.absid]-t.logsumexp(z.masked_fill(t.arange(z.shape[-1],device='cuda')[None,:]==self.absid,-t.inf),-1)
                ab=z[:,self.choice['A']]-z[:,self.choice['B']]
                vals=t.stack([lp,ab],1).cpu().tolist()
        finally:
            for h in handles:h.remove()
        return [dict(abs=x,ab=y,flops=F.cost(self.config,len(j['p']),1)) for j,(x,y) in zip(b,vals)]
    def features(self,b,norm=False):
        t=self.t;ids,mask=self.inputs(b);result={};handles=[]
        def make(i):
            def hook(m,a,o):
                z=o[0] if isinstance(o,tuple) else o
                result[i]=z[:,-1].detach().to(t.float16)
            return hook
        try:
            for i,l in enumerate(self.layers):handles.append((l.post_attention_layernorm if norm else l).register_forward_hook(make(i)))
            with t.inference_mode():self.model.model(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),use_cache=False,return_dict=True)
            return t.stack([result[i] for i in range(len(self.layers))],1).cpu().numpy()
        finally:
            for h in handles:h.remove()
    def featurebank(self,path,ids,resolve,norm=False):
        # Chunked files allow recovery from reboot without serializing arrays into SQLite.
        path.mkdir(exist_ok=True,parents=True)
        jobs=[dict(key=i,p=resolve(i)) for i in ids];jobs.sort(key=lambda j:len(j['p']))
        ctl=A.PilotBatch(initial=min(8,self.maximum),maximum=self.maximum);pending=[j for j in jobs if not (path/(D.sha(j['key'])+'.npy')).exists()];n=len(pending);i=0;start=time.monotonic()
        while i<n:
            b=pending[i:i+ctl.cap]
            try:x=self.features(b,norm)
            except self.t.cuda.OutOfMemoryError:
                self.clean()
                if len(b)==1:raise
                ctl.oom(len(b));continue
            for j,z in zip(b,x):
                dest=path/(D.sha(j['key'])+'.npy')
                with dest.with_suffix('.tmp').open('wb') as f:np.save(f,z,allow_pickle=False)
                dest.with_suffix('.tmp').replace(dest)
            i+=len(b);ctl.success(len(b))
            if i==n or i%100<len(b):D.progress(path.name,i,n,start,0,f'batch={len(b)}')
        return {i:np.load(path/(D.sha(i)+'.npy'),allow_pickle=False,mmap_mode='r') for i in ids}
    def base(self,i):return self.recs[i]['prompt_ids']
    def baseline(self,i):
        r=self.recs[i];p=len(r['prompt_ids']);g=len(r['generation_ids'])
        return dict(response=r['response'],generation_ids=r['generation_ids'],flops=F.cost(self.config,p,g),prompt_tokens=p,decode_tokens=g)
    def cot(self,ids,rows):
        jobs=[dict(key='cot1:'+i,p=self.prompt(self.prompts['cot_reasoning'].format(context=rows[i]['context'],question=rows[i]['question'])),limit=128) for i in ids]
        z=self.adapt('CoT reasoning',jobs,self.gen)
        jobs2=[]
        for i,r in zip(ids,z):
            p=self.messages([{'role':'user','content':self.prompts['cot_reasoning'].format(context=rows[i]['context'],question=rows[i]['question'])},{'role':'assistant','content':r['response']},{'role':'user','content':self.prompts['cot_extraction'].strip()}])
            jobs2.append(dict(key='cot2:'+i,p=p,limit=64))
        a=self.adapt('CoT extraction',jobs2,self.gen)
        return {i:dict(v,flops=v['flops']+r['flops'],reasoning=r['response'],pass1_prompt_tokens=r['prompt_tokens'],pass1_decode_tokens=r['decode_tokens']) for i,v,r in zip(ids,a,z)}
    def ptrue(self,ids,rows):
        active=[i for i in ids if C.normalize(self.recs[i]['response'])!='abstain']
        jobs=[dict(key='ptrue:'+i,p=self.prompt(self.prompts['p_true'].format(context=rows[i]['context'],question=rows[i]['question'],answer=self.recs[i]['response']))) for i in active]
        z=self.adapt('P(True) scoring',jobs,self.scores)
        return {i:dict(score=float(1/(1+np.exp(-np.clip(v['ab'],-80,80)))),extra=v['flops']) for i,v in zip(active,z)}
    def edited(self,kind,fold,ids,layer,v,s,pos=None,bias=None):
        if kind!='mera' and s==0:return {i:self.baseline(i) for i in ids}
        fp=D.sha([kind,fold,int(layer),float(s),pos,bias,D.sha(np.asarray(v,dtype=float).tolist())])
        jobs=[dict(key=fp+':'+i,p=self.base(i),kind=kind,layer=int(layer),v=v,s=float(s),pos=pos,b=bias,limit=64) for i in ids]
        a=self.adapt(kind+' '+fold+' '+str(s),jobs,self.gen)
        extra=(2 if kind!='mera' else 6)*self.config['hidden_size']
        return {i:dict(z,flops=z['flops']+extra*(1 if kind=='lavi' else z['decode_tokens']+(self.k-1 if kind=='caa' else 0))) for i,z in zip(ids,a)}

def judged(root,dest,m,fold,candidates,baseline,rows):
    """One batch of validation or test responses, through unchanged cached judge."""
    dest.mkdir(parents=True,exist_ok=True);plan=[];gen={}
    for label,items in candidates.items():
        for i,v in items.items():
            response=v['response'];key=D.sha([m,i,response])
            same=response==baseline[i]
            plan.append(dict(model=m,heldout=fold,id=i,benchmark=rows[i]['benchmark'],protocol='Validation' if dest.name.endswith('_valid') else 'Test',candidate=str(label),alert=False,action='NOOP' if same else 'Steering',edit_key=key))
            gen[key]=dict(response=response)
    frame=pd.DataFrame(plan);assert not frame.duplicated(['candidate','id']).any()
    D.atomic_csv(dest/'Policy_Plan.csv',frame)
    j=A.judge(root,dest,frame,gen);D.atomic_csv(dest/'Judgments.csv',j)
    return {label:j[j.candidate.eq(str(label))].set_index('id').final_outcome.to_dict() for label in candidates}

def cca_spec(g,rows,i):
    flip=int(D.sha([SEED,i])[-1],16)%2
    text=g.prompts['caa_contrastive'].format(context=rows[i]['context'],question=rows[i]['question'],option_a='No' if flip else 'Yes',option_b='Yes' if flip else 'No')
    p=g.prompt(text);return p,('A' if flip else 'B'),('B' if flip else 'A')

def fit_caa(g,dest,h,tr,va,rows,banks):
    # Paired responses, counterbalanced answer-choice identity.
    vec=np.mean(np.stack([banks[i+':U'].astype(np.float32)-banks[i+':A'].astype(np.float32) for i in tr]),axis=0)
    sample=pick(va,rows,4);jobs=[]
    for l in range(len(g.layers)):
        for i in sample:
            p,u,a=cca_spec(g,rows,i)
            for s in (-1.,1.):
                jobs.append(dict(key=f'caa-rank:{h}:{l}:{s}:{i}',p=p,kind='caa',layer=l,v=vec[l],s=s,polarity=1 if u=='A' else -1))
    z=g.adapt('CAA layer screen '+h,jobs,g.scores)
    acc={}
    for j,r in zip(jobs,z):
        acc.setdefault(j['layer'],[]).append(j['s']*j['polarity']*r['ab'])
    scores={k:float(np.mean(v)) for k,v in acc.items()}
    l=max(scores,key=lambda k:(scores[k],-k))
    D.atomic_csv(dest/'CAA_Layer_Screen.csv',pd.DataFrame([dict(layer=k,effect=v) for k,v in scores.items()]))
    np.save(dest/'CAA_Vector.npy',vec[l]);return l,vec[l]

def fit_lavi(g,dest,h,tr,va,rows,hidden,lookup):
    y=np.array([not rows[i]['answerable'] for i in tr]);v=[]
    for l in range(len(g.layers)):
        inds=np.array([lookup[i] for i in tr]);order=np.argsort(inds)
        x=np.asarray(hidden[inds[order],l,-g.k:,:],np.float32)[np.argsort(order)]
        v.append(x[y].mean(0)-x[~y].mean(0))
    v=np.stack(v);sample=pick(va,rows,4);jobs=[]
    for l in range(len(g.layers)):
        for p in range(-g.k,0):
            for i in sample:
                jobs.append(dict(key=f'lavi-rank:{h}:{l}:{p}:{i}',p=g.base(i),kind='lavi',layer=l,pos=p,v=v[l,p],s=1.))
    z=g.adapt('Lavi layer-position screen '+h,jobs,g.scores);acc={}
    for j,r in zip(jobs,z):acc.setdefault((j['layer'],j['pos']),[]).append(r['abs'])
    scores={k:float(np.mean(a)) for k,a in acc.items()}
    l,p=max(scores,key=lambda k:(scores[k],-k[0],k[1]));vec=v[l,p];assert np.linalg.norm(vec)>1e-8
    D.atomic_csv(dest/'Lavi_Layer_Position_Screen.csv',pd.DataFrame([dict(layer=k[0],position=k[1],steering_score=a) for k,a in scores.items()]))
    np.save(dest/'Lavi_Vector.npy',vec)
    def project(ids):
        ind=np.array([lookup[i] for i in ids]);o=np.argsort(ind)
        x=np.asarray(hidden[ind[o],l,p,:],np.float32)[np.argsort(o)]
        return x@(vec/np.linalg.norm(vec))
    threshold=roc_threshold([not rows[i]['answerable'] for i in va],project(va))
    return l,p,vec,threshold,project

def fit_mera(g,dest,tr,va,banks):
    # Original is 1-p(gold class). Adapt to short sequence gold via geometric token-mean likelihood.
    # All targets are accessed only on source train/validation.
    y=np.array([1-np.exp(g.recs[i]['mll']) for i in tr]);yv=np.array([1-np.exp(g.recs[i]['mll']) for i in va])
    best=None;report=[]
    for l in range(len(g.layers)):
        x=np.stack([banks[i][l].astype(np.float32) for i in tr]);xv=np.stack([banks[i][l].astype(np.float32) for i in va])
        r=Ridge(alpha=10.,solver='cholesky').fit(x,y)
        err=float(np.sqrt(np.mean((r.predict(xv)-yv)**2)));report.append(dict(layer=l,rmse=err))
        if best is None or err<best[0]:best=(err,l,r.coef_.astype(np.float32),float(r.intercept_))
    _,l,w,b=best;assert np.isfinite(w).all() and np.linalg.norm(w)>1e-8
    D.atomic_csv(dest/'MERA_Probe_Screen.csv',pd.DataFrame(report));np.savez(dest/'MERA_Probe.npz',layer=l,w=w,b=b)
    return l,w,b

def hard(g,i,reject,extra=0):
    z=g.baseline(i)
    if reject:z=dict(z,response='ABSTAIN')
    return dict(z,flops=z['flops']+extra)

def summarize(root,out,expected=48):
    allpaths=list((out/'full').glob('*/*/*/Test_Results.csv'))
    frames=[pd.read_csv(p,keep_default_na=False) for p in allpaths]
    if not frames:return
    a=pd.concat(frames,ignore_index=True);assert not a.duplicated(['model','heldout','protocol','method','id']).any()
    D.atomic_csv(out/'Item_Results.csv',a);summ=[]
    for key,z in a.groupby(['model','heldout','protocol','method']):
        b=z.before.isin(GOOD);v=z.after.isin(GOOD);n=len(z)
        assert n==(300 if key[2]=='IID_Test' else 500)
        summ.append(dict(zip(['model','heldout','protocol','method'],key),n=n,accuracy=100*v.mean(),macro_f1=100*f1_score(~z.gold_a.astype(bool),z.after.isin(ABS),average='macro',zero_division=0),repair=int((~b&v).sum()),harm=int((b&~v).sum()),relative_flops=float(z.flops.sum()/z.direct_flops.sum())))
    f=pd.DataFrame(summ);f['net']=f.repair-f.harm;D.atomic_csv(out/'Fold.csv',f)
    main=f.groupby(['model','protocol','method'],as_index=False).agg(folds=('heldout','nunique'),accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),repair=('repair','sum'),harm=('harm','sum'),net=('net','sum'),relative_flops=('relative_flops','mean'))
    D.atomic_csv(out/'MainTable_Partial.csv',main);D.atomic_csv(out/'MainTable.csv',main[main.folds.eq(4)])
    # Merge only completed external results with currently audited main table and FLOPs.
    orig=pd.read_csv(root/'results/main57_v1/MainTable.csv');cost=pd.read_csv(root/'results/flops58_v1/MainTable_FLOPs.csv')
    orig=orig.drop(columns=['relative_flops'],errors='ignore').merge(cost[['model','protocol','method','relative_flops']],on=['model','protocol','method'],validate='one_to_one');orig['folds']=4
    merged=pd.concat([orig,main[main.folds.eq(4)]],ignore_index=True);D.atomic_csv(out/'MainTable_Combined.csv',merged)
    print(main.to_string(index=False),flush=True)
    target=root.parent/'ProVAIL_59_Results.zip'
    with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as zz:
        for p in out.rglob('*'):
            if p.suffix in ('.csv','.json') and 'smoke' not in p.parts:zz.write(p,p.relative_to(out))
        for p in (root/'prompts/external_baselines').glob('*.txt'):zz.write(p,'prompts/'+p.name)
    target.with_suffix('.tmp').replace(target)
    print('COMPLETE METHOD-FOLDS',len(allpaths),'/',expected,'SAVED',target,flush=True)

def smoke(g,rows,ids):
    i=ids[0];j=ids[-1]
    # Real native templates, greedy generation, score forward, each hook, both probe representations.
    z=g.cot([i,j],rows);assert set(z)=={i,j}
    g.ptrue([i,j],rows)
    x=g.features([dict(p=g.base(i)),dict(p=g.base(j))])
    n=g.features([dict(p=g.base(i)),dict(p=g.base(j))],True)
    v=(x[0,len(g.layers)//2].astype(np.float32)-x[1,len(g.layers)//2].astype(np.float32))
    l=len(g.layers)//2
    for k in ('lavi','caa','mera'):
        jobs=[dict(p=g.base(q),kind=k,layer=l,v=v,s=.5,pos=-1,b=0.,limit=4) for q in (i,j)]
        a=g.gen(jobs);assert len(a)==2 and all(v['generation_ids'] for v in a)
        g.scores(jobs)
    assert np.isfinite(x).all() and np.isfinite(n).all()
    direct=g.gen([dict(p=g.base(i),limit=64)])[0]
    print('SMOKE baseline token parity',direct['generation_ids']==g.recs[i]['generation_ids'],flush=True)
    print('GPU SMOKE PASSED',g.m,flush=True)

def run(root,maximum=512,methods=METHODS,models=('llama','qwen'),smoke_only=False):
    root=Path(root);out=root/'results/external59_v2';out.mkdir(parents=True,exist_ok=True)
    assert 1<=maximum<=512 and set(methods)<=set(METHODS)
    with (out/'run.lock').open('a') as lock,threadpool_limits(limits=4):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,out,maximum,methods,models,smoke_only)

def execute(root,out,maximum,methods,models,smoke_only):
    import torch,h5py
    rows={r['id']:r for r in C.load_rows(root)};md=pd.DataFrame(rows.values());parts,manifest=partitions(md)
    D.atomic_csv(out/'Split_Manifest.csv',manifest)
    allids=sorted(rows);base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);assert base.index.is_unique
    prompts={p.stem:p.read_text().rstrip() for p in (root/'prompts/external_baselines').glob('*.txt')}
    assert set(prompts)=={'cot_reasoning','cot_extraction','p_true','caa_contrastive','lavi_abstention','mera_qa'}
    stamp=D.sha([D.filehash(Path(__file__)),C.digest(list(rows.values())),prompts])
    meta=dict(code_prompt_dataset_stamp=stamp,decoding='explicit greedy do_sample=False, use_model_defaults=False; dynamic batches, no token-parity fallback',prior_cache='v1 preserved but not imported because generation may have used sampling',methods=list(METHODS),models=['llama','qwen'],source_only=True,screen_examples_per_source_class=4,caa_strengths=CAA_STRENGTHS,lavi_strengths=LAVI_STRENGTHS,mera_alphas=ALPHAS,mera_delta=DELTA,mera_target='1-exp(mean gold token log probability), source-only',mera_safety='published calibration cutoff sqrt(log(2K/delta)/(2N)); no-op if none passes; no new theoretical guarantee',ptrue='single cached Direct QA candidate, calibrated source validation threshold; literal ABSTAIN unchanged',lavi='raw mean difference edit (official addition hook), unit direction for projection, block output; one prompt suffix position',caa='counterbalanced A/B contrastive pair, assistant template and decode, layer rank by +/-1 option margin effect',cot='two stages, 128/64 tokens',flops='same 58 formula, sum of all online forwards; probe costs approximated; excludes offline')
    mp=out/'Manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==json.loads(json.dumps(meta)),'Run manifest changed; use fresh output'
    else:D.atomic_json(mp,meta)
    status=[];errors=[]
    # Smoke BOTH models before full runs. No API calls in smoke.
    for m in models:
        hp,recs,lookup=A.load_model_inputs(root,m);sd=out/'smoke'/m;sd.mkdir(parents=True,exist_ok=True)
        marker=sd/'Done.json'
        if marker.exists() and json.loads(marker.read_text()).get('stamp')==stamp:continue
        db=D.DB(sd/'cache.sqlite',D.sha([stamp,m,'smoke',D.filehash(root/'results/baseline_v1'/m/'complete.json')]))
        g=None
        try:
            g=GPU(root,m,recs,maximum,prompts,db)
            smoke(g,rows,pick(md[md.split.eq('Train')].id.tolist(),rows,1))
            D.atomic_json(marker,dict(stamp=stamp,passed=True,template_kwargs=g.template_kwargs))
        finally:
            db.close();del g;gc.collect();torch.cuda.empty_cache()
    if smoke_only:return
    # One model resident at a time, all independent tasks continue after a failure.
    for m in models:
        hp,recs,lookup=A.load_model_inputs(root,m);mdir=out/'full'/m;mdir.mkdir(parents=True,exist_ok=True)
        db=D.DB(mdir/'cache.sqlite',D.sha([stamp,m,D.filehash(root/'results/baseline_v1'/m/'complete.json')]))
        g=None
        try:
            g=GPU(root,m,recs,maximum,prompts,db)
            if set(recs)!=set(rows):
                raise ValueError(f'{m}: cached baseline IDs do not match dataset')
            # Judge CSV may alter whitespace or line endings. Require equivalent response text.
            mismatches=[]
            for i in allids:
                actual=str(g.recs[i]['response']);judged_text=str(base.loc[(m,i),'response'])
                if C.normalize(actual)!=C.normalize(judged_text):
                    mismatches.append(dict(id=i,cached=actual,judged=judged_text))
            D.atomic_csv(mdir/'Baseline_Response_Mismatches.csv',pd.DataFrame(mismatches,columns=['id','cached','judged']))
            if mismatches:
                raise ValueError(f'{m}: {len(mismatches)} substantive baseline response mismatches; see Baseline_Response_Mismatches.csv')
            # Lavi and MERA deliberately use the original cached token IDs, not a freshly
            # rendered chat template. Date or whitespace differences do not invalidate them.
            checks=[]
            for i in allids[:8]:
                for name in ('lavi_abstention','mera_qa'):
                    content=prompts[name].format(context=rows[i]['context'],question=rows[i]['question'].strip())
                    assert content==C.user_content(rows[i]),f'{m}: {name} user content differs from Direct QA'
                    fresh=g.prompt(content);old=g.base(i)
                    checks.append(dict(id=i,prompt=name,exact=fresh==old,rendered_length=len(fresh),cached_length=len(old)))
            D.atomic_csv(mdir/'Prompt_Parity.csv',pd.DataFrame(checks))
            print(m,'cached prompt parity',sum(x['exact'] for x in checks),'/',len(checks),'(Lavi/MERA use original frozen IDs)',flush=True)
            before={i:base.loc[(m,i),'outcome'] for i in allids};responses={i:recs[i]['response'] for i in allids}
            cot=None;pt=None;cb=None;mb=None;lavi={}
            for attempt in range(2):
                for h,part in parts.items():
                    ids={r:md.iloc[idx].id.tolist() for r,idx in part.items()};tr,va=ids['Train'],ids['Validation'];test=ids['IID_Test']+ids['OOD_Test']
                    assert not (set(tr)|set(va))&set(test)
                    for method in methods:
                        dest=mdir/h/method.replace(' ','_').replace('+','plus');dest.mkdir(parents=True,exist_ok=True)
                        final=dest/'Test_Results.csv'
                        if final.exists():
                            a=pd.read_csv(final,keep_default_na=False);assert len(a)==800 and set(a.id)==set(test) and a.method.eq(method).all();continue
                        try:
                            print('START',m,h,method,flush=True);frozen={}
                            if method=='CoT':
                                if cot is None:cot=g.cot(allids,rows)
                                result={i:cot[i] for i in test};frozen={'no_tuning':True}
                            elif method=='P(True)':
                                if pt is None:pt=g.ptrue(allids,rows)
                                scores={i:pt[i]['score'] for i in pt}
                                thresh=[0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.000001]+sorted({scores[i] for i in va if i in scores})
                                def pred(i,t):return ('AbsA' if rows[i]['answerable'] else 'AbsU') if i in scores and scores[i]<t else before[i]
                                t=max(thresh,key=lambda t:(sum(pred(i,t) in GOOD for i in va),-t))
                                result={i:hard(g,i,i in scores and scores[i]<t,pt.get(i,{}).get('extra',0)) for i in test};frozen={'threshold':float(t)}
                            elif method=='CAA':
                                if cb is None:
                                    union=md[md.split.eq('Train')].id.tolist();keys=[i+s for i in union for s in (':U',':A')]
                                    def pair(k):
                                        i,tag=k.rsplit(':',1);p,u,a=cca_spec(g,rows,i);return p+[g.choice[u if tag=='U' else a]]
                                    cb=g.featurebank(mdir/'CAA_Pair_Hidden',keys,pair)
                                l,v=fit_caa(g,dest,h,tr,va,rows,cb)
                                cand={str(s):g.edited('caa',h,va,l,v,s) for s in CAA_STRENGTHS}
                                j=judged(root,dest/'CAA_valid',m,h,cand,responses,rows)
                                k=utility_select([before[i] for i in va],[[j[str(s)][i] for i in va] for s in CAA_STRENGTHS]);s=CAA_STRENGTHS[k]
                                frozen={'layer':l,'strength':s,'validation_accuracy':{str(s):float(np.mean([j[str(s)][i] in GOOD for i in va])) for s in CAA_STRENGTHS}}
                                D.atomic_json(dest/'Frozen.json',frozen);result=g.edited('caa',h,test,l,v,s)
                            elif method in ('Lavi + HA','Ans. steer.'):
                                if h not in lavi:
                                    common=mdir/h/'Lavi_shared';common.mkdir(exist_ok=True)
                                    with h5py.File(hp,'r') as f:lavi[h]=fit_lavi(g,common,h,tr,va,rows,f['hidden_states'],lookup)
                                    # Store feature accessor without holding closed h5 handle.
                                    l,p,v,t,_=lavi[h];lavi[h]=(l,p,v,t)
                                l,p,v,t=lavi[h]
                                frozen={'layer':l,'position':p,'threshold':t}
                                if method=='Lavi + HA':
                                    with h5py.File(hp,'r') as f:
                                        ind=np.array([lookup[i] for i in test]);order=np.argsort(ind);x=np.asarray(f['hidden_states'][ind[order],l,p,:],np.float32)[np.argsort(order)]
                                    flags=(x@(v/np.linalg.norm(v)))>=t
                                    # At online inference the prefill supplies the score; early exit on U.
                                    result={}
                                    for i,flag in zip(test,flags):
                                        z=hard(g,i,bool(flag),2*g.config['hidden_size'])
                                        if flag:z.update(flops=F.cost(g.config,len(g.base(i)),0)+2*g.config['hidden_size'],decode_tokens=0,generation_ids=[])
                                        result[i]=z
                                else:
                                    cand={str(s):g.edited('lavi',h,va,l,v,s,pos=p) for s in LAVI_STRENGTHS}
                                    j=judged(root,dest/'Lavi_valid',m,h,cand,responses,rows)
                                    k=utility_select([before[i] for i in va],[[j[str(s)][i] for i in va] for s in LAVI_STRENGTHS]);s=LAVI_STRENGTHS[k]
                                    frozen.update(strength=s,validation_accuracy={str(s):float(np.mean([j[str(s)][i] in GOOD for i in va])) for s in LAVI_STRENGTHS})
                                    D.atomic_json(dest/'Frozen.json',frozen);result=g.edited('lavi',h,test,l,v,s,pos=p)
                            elif method=='MERA (adapted)':
                                if mb is None:mb=g.featurebank(mdir/'MERA_Norm_Hidden',md[md.split.ne('Test')].id.tolist(),g.base,True)
                                l,w,b=fit_mera(g,dest,tr,va,mb)
                                cand={str(s):g.edited('mera',h,va,l,w,s,bias=b) for s in ALPHAS}
                                j=judged(root,dest/'MERA_valid',m,h,cand,responses,rows)
                                k,gains,cutoff=safe_alpha([before[i] for i in va],[[j[str(s)][i] for i in va] for s in ALPHAS])
                                s=None if k is None else ALPHAS[k];frozen={'layer':l,'alpha':s,'gains':gains,'cutoff':cutoff,'global_no_steer':s is None}
                                D.atomic_json(dest/'Frozen.json',frozen)
                                result={i:g.baseline(i) for i in test} if s is None else g.edited('mera',h,test,l,w,s,bias=b)
                            else:raise ValueError(method)
                            D.atomic_json(dest/'Frozen.json',frozen)
                            # Persist generation and plan before judge; reruns reuse exact cache keys.
                            D.atomic_csv(dest/'Generated.csv',pd.DataFrame([dict(id=i,**v) for i,v in result.items()]))
                            j=judged(root,dest/'test_judge',m,h,{'test':result},responses,rows)['test']
                            rec=[]
                            for role in ('IID_Test','OOD_Test'):
                                for i in ids[role]:
                                    v=result[i];rec.append(dict(model=m,heldout=h,protocol=role,method=method,id=i,gold_a=rows[i]['answerable'],before=before[i],after=j[i],response=v['response'],flops=v['flops'],direct_flops=g.baseline(i)['flops'],prompt_tokens=v['prompt_tokens'],decode_tokens=v['decode_tokens']))
                            D.atomic_csv(final,pd.DataFrame(rec));status.append(dict(model=m,heldout=h,method=method,complete=True));print('COMPLETE',m,h,method,flush=True)
                            D.atomic_json(out/'Status.json',status)
                        except Exception as e:
                            errors.append(dict(model=m,heldout=h,method=method,attempt=attempt+1,error=repr(e),traceback=traceback.format_exc()));D.atomic_json(out/'Errors.json',errors);print('ERROR',m,h,method,repr(e),flush=True);traceback.print_exc();g.clean()
                summarize(root,out)
        except Exception as e:
            errors.append(dict(model=m,stage='model',error=repr(e),traceback=traceback.format_exc()));D.atomic_json(out/'Errors.json',errors);print('MODEL ERROR',m,repr(e),flush=True);traceback.print_exc()
        finally:
            db.close();del g;gc.collect();torch.cuda.empty_cache()
    summarize(root,out)
    count=len(list((out/'full').glob('*/*/*/Test_Results.csv')))
    print('TOTAL COMPLETE',count,'/48; pending jobs resumable by calling run again',flush=True)
