"""Frozen-prompt abstention bias controls. No changes to experiment 59."""
from pathlib import Path
import gc,json,zipfile,fcntl
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from . import provail_external59 as E
from . import provail_overnight52 as O
D=E.D
BETAS=(0.,.5,1.,2.,4.,8.)
MODES=('First-token bias','Prefix logit bias')

def apply_bias(ids,scores,width,seq,beta,mode):
    step=ids.shape[1]-width
    if step>=len(seq) or (mode==MODES[0] and step):return scores
    if step==0:scores[:,seq[0]]+=beta
    else:
        prefix=ids[:,width:]
        mask=(prefix==ids.new_tensor(seq[:step])).all(dim=1)
        scores[mask,seq[step]]+=beta[mask]
    return scores

class GPU(E.GPU):
    def biased(self,b):
        from transformers import GenerationConfig,LogitsProcessor,LogitsProcessorList
        t=self.t;ids,mask=self.inputs(b);width=ids.shape[1]
        seq=self.tok.encode('ABSTAIN',add_special_tokens=False)
        beta=t.tensor([j['beta'] for j in b],device=ids.device,dtype=t.float32)
        mode=b[0]['mode'];assert all(j['mode']==mode for j in b)
        class Processor(LogitsProcessor):
            def __call__(self,input_ids,scores):
                return apply_bias(input_ids,scores,width,seq,beta.to(scores.dtype),mode)
        cfg=GenerationConfig(do_sample=False,max_new_tokens=64,use_cache=True,eos_token_id=list(self.eos),pad_token_id=self.tok.pad_token_id,bos_token_id=self.tok.bos_token_id)
        with t.inference_mode():
            generated=self.model.generate(input_ids=ids,attention_mask=mask,generation_config=cfg,do_sample=False,use_model_defaults=False,logits_to_keep=1,logits_processor=LogitsProcessorList([Processor()]))[:,width:].cpu().tolist()
        out=[]
        for j,s in zip(b,generated):
            s=E.trim_generated(s,self.eos);p=len(j['p'])
            out.append(dict(response=self.tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=s,flops=E.F.cost(self.config,p,len(s)),prompt_tokens=p,decode_tokens=len(s)))
        return out

def metrics(a):
    b=a.before.isin(E.GOOD);c=a.after.isin(E.GOOD);ab=a.after.isin(E.ABS)
    return dict(n=len(a),accuracy=100*c.mean(),macro_f1=100*f1_score(~a.gold_a.astype(bool),ab,average='macro',zero_division=0),abstention_rate=100*ab.mean(),repair=int((~b&c).sum()),harm=int((b&~c).sum()),net=int(c.sum()-b.sum()),relative_flops=a.flops.sum()/a.direct_flops.sum())

def select(v,target):
    return (max(v,key=lambda b:(v[b]['net'],-b)),min(v,key=lambda b:(abs(v[b]['abstention_rate']-target),-v[b]['net'],b)))

def run(root,maximum=512,smoke_only=False):
    root=Path(root);out=root/'results/bias60_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,out,maximum,smoke_only)

def execute(root,out,maximum,smoke_only):
    import torch
    assert 1<=maximum<=512
    rows={r['id']:r for r in E.C.load_rows(root)};md=pd.DataFrame(rows.values());parts,manifest=E.partitions(md)
    D.atomic_csv(out/'Split_Manifest.csv',manifest)
    base=pd.read_csv(root/'results/baseline_v1/judging/Baseline_Judgments.csv',keep_default_na=False).set_index(['model','id']);assert base.index.is_unique
    main=pd.read_csv(root/'results/main57_v1/Item_Results.csv',keep_default_na=False)
    stamp=D.sha([D.filehash(Path(__file__)),D.filehash(Path(E.__file__)),E.C.digest(list(rows.values()))])
    D.atomic_json(out/'Manifest.json',dict(stamp=stamp,betas=BETAS,modes=MODES,selection='validation only',zero='frozen Direct QA',prefix='finite additive bias only on exact generated prefix; no forced completion',test_sweep='descriptive only',flops='same estimator as 59; excludes tiny bias addition'))
    for m,l,scope in O.CONFIGS[:2]:
        _,recs,_=E.A.load_model_inputs(root,m);assert set(recs)==set(rows)
        dest=out/m;dest.mkdir(exist_ok=True)
        db=D.DB(dest/'generation.sqlite',D.sha([stamp,m,D.filehash(root/'results/baseline_v1'/m/'complete.json')]))
        g=None
        try:
            g=GPU(root,m,recs,maximum,{},db)
            seq=g.tok.encode('ABSTAIN',add_special_tokens=False);assert g.tok.decode(seq)=='ABSTAIN'
            ids=sorted(rows);before={i:base.loc[(m,i),'outcome'] for i in ids};responses={i:recs[i]['response'] for i in ids}
            assert all(E.C.normalize(responses[i])==E.C.normalize(str(base.loc[(m,i),'response'])) for i in ids)
            probe=[dict(p=g.base(i),beta=0.,mode=MODES[1]) for i in ids[:2]]
            assert g.biased(probe)==g.gen(probe),'zero bias parity failed'
            for mode in MODES[1:]:
                test=g.biased([dict(p=g.base(i),beta=8.,mode=mode) for i in ids[:2]])
                assert len(test)==2 and all(x['generation_ids'] for x in test)
            print('GPU SMOKE PASSED',m,seq,flush=True)
            if smoke_only:continue
            for mode in MODES[1:]:
                bank={0.:{i:g.baseline(i) for i in ids}}
                for beta in BETAS[1:]:
                    jobs=[dict(key=D.sha([mode,beta,i]),p=g.base(i),beta=beta,mode=mode) for i in ids]
                    bank[beta]=dict(zip(ids,g.adapt(f'{m} {mode} beta={beta}',jobs,g.biased)))
                for h,part in parts.items():
                    fd=dest/h/mode.replace(' ','_');fd.mkdir(parents=True,exist_ok=True)
                    roles={r:md.iloc[idx].id.tolist() for r,idx in part.items()};va=roles['Validation'];assert not set(va)&set(roles['IID_Test']+roles['OOD_Test'])
                    prev=root/'results/train53_v1'/f'{m}_L{l}_{scope}'/h
                    fixed=int(json.loads((prev/'Done.json').read_text())['fixed'])
                    j=pd.read_csv(prev/'Judgments.csv',keep_default_na=False);sv=j[(j.role=='Validation')&(j.action_id==fixed)].set_index('id');assert set(sv.index)==set(va)
                    target=100*sv.final_outcome.isin(E.ABS).mean()
                    def evaluate(role):
                        q=roles[role];cand={str(b):{i:bank[b][i] for i in q} for b in BETAS}
                        jj=E.judged(root,fd/(role+'_valid' if role=='Validation' else role+'_judge'),m,h,cand,responses,rows)
                        frames={}
                        for b in BETAS:
                            assert set(jj[str(b)])==set(q)
                            frames[b]=pd.DataFrame([dict(model=m,heldout=h,protocol=role,mode=mode,beta=b,id=i,gold_a=rows[i]['answerable'],before=before[i],after=jj[str(b)][i],response=bank[b][i]['response'],flops=bank[b][i]['flops'],direct_flops=bank[0.][i]['flops']) for i in q])
                        assert all(frames[0.].before==frames[0.].after)
                        return frames
                    v=evaluate('Validation');vm={b:metrics(a) for b,a in v.items()};best,matched=select(vm,target)
                    D.atomic_json(fd/'Frozen.json',dict(utility_beta=best,matched_beta=matched,steering_validation_abstention_rate=target,validation=vm))
                    sweep=[];selected=[];items=[]
                    for role in ('Validation','IID_Test','OOD_Test'):
                        frames=v if role=='Validation' else evaluate(role)
                        for b,a in frames.items():sweep.append(dict(model=m,heldout=h,protocol=role,mode=mode,beta=b,**metrics(a)))
                        if role=='Validation':continue
                        ref=main[(main.model==m)&(main.heldout==h)&(main.protocol==role)&(main.method=='Utility-opt. fixed')];assert set(ref.id)==set(roles[role])
                        rate=100*ref.after.isin(E.ABS).mean()
                        for label,b in [('Utility',best),('Matched',matched)]:
                            a=frames[b];met=metrics(a);selected.append(dict(model=m,heldout=h,protocol=role,method=mode+' / '+label,beta=b,steering_abstention_rate=rate,rate_gap=met['abstention_rate']-rate,**met));items.append(a.assign(policy=label))
                    D.atomic_csv(fd/'Sweep.csv',pd.DataFrame(sweep));D.atomic_csv(fd/'Selected.csv',pd.DataFrame(selected));D.atomic_csv(fd/'Items.csv',pd.concat(items));print('COMPLETE',m,h,mode,flush=True)
        finally:
            db.close();del g;gc.collect();torch.cuda.empty_cache()
    if smoke_only:return
    f=pd.concat([pd.read_csv(p) for p in out.glob('*/*/*/Selected.csv')]);D.atomic_csv(out/'Fold.csv',f)
    summary=f.groupby(['model','protocol','method'],as_index=False).agg(folds=('heldout','nunique'),accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),abstention_rate=('abstention_rate','mean'),steering_abstention_rate=('steering_abstention_rate','mean'),rate_gap=('rate_gap','mean'),repair=('repair','sum'),harm=('harm','sum'),net=('net','sum'),relative_flops=('relative_flops','mean'))
    D.atomic_csv(out/'MainTable.csv',summary);print(summary.to_string(index=False))
    target=root.parent/'ProVAIL_60_Results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ('.csv','.json'):z.write(p,p.relative_to(out))
    print('SAVED',target)
