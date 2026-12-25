"""Paired teacher-forcing proxy audit; source Train only, no generation."""
from pathlib import Path
import json, gc, time, zipfile
import numpy as np
import pandas as pd
from .provail_common import MODELS
from .provail_pilot_design import delta, edit_key, filehash, DB
from .provail_outcome_screening import validate_inputs, model_identity
from .provail_scope_core import scopes
from .provail_scope_gpu import ScopeGPU, run_adaptive
from .provail_pilot_acquisition import PilotBatch

def analyze(df,out):
    from sklearn.metrics import roc_auc_score, average_precision_score
    from scipy.stats import spearmanr, pearsonr
    from scipy.stats import norm
    # Group split globally by original dataset group, shared across folds/models.
    import hashlib
    df['partition']=df.group_id.map(lambda x:'calibration' if int(hashlib.sha256(('42:'+str(x)).encode()).hexdigest(),16)%10<7 else 'audit')
    metrics=[]; thresholds=[]; bins=[]
    def stats(g,t):
        y=g.event.to_numpy(); hit=g.proxy_score.to_numpy()>=t; n=int(hit.sum()); tp=int(y[hit].sum()); p=tp/n if n else 0.; z=1.96
        lo=(p+z*z/(2*n)-z*np.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n) if n else 0.
        return dict(n=len(g),selected=n,tp=tp,precision=p,precision_wilson_lower=lo,recall=tp/max(1,int(y.sum())),coverage=n/max(1,len(g)))
    for (m,b),g in df.groupby(['model','before']):
        g=g.copy();g['event']=g.harm if b else g.repair;g['proxy_score']=-g.delta_mll if b else g.delta_mll
        for label,h in [('all',g),*list(g.groupby('baseline_outcome')),*[(f'{d}:{s}',v) for (d,s),v in g.groupby(['direction','sign'])]]:
            y=h.event; x=h.proxy_score
            valid=y.nunique()>1 and x.nunique()>1
            metrics.append(dict(model=m,before=b,group=label,n=len(h),event_rate=y.mean(),pearson=pearsonr(x,y).statistic if valid else np.nan,spearman=spearmanr(x,y).statistic if valid else np.nan,auroc=roc_auc_score(y,x) if valid else np.nan,auprc=average_precision_score(y,x) if valid else np.nan))
        cal=g[g.partition=='calibration']; audit=g[g.partition=='audit']
        grid=np.unique(np.r_[0,np.quantile(cal.proxy_score,np.linspace(0,1,201))]); grid=grid[grid>=0]
        for target in [.8,.9,.95]:
            candidates=[(float(t),stats(cal,t)) for t in grid]; eligible=[(t,s) for t,s in candidates if s['selected']>=30 and s['precision_wilson_lower']>=target]
            if not eligible:
                thresholds.append(dict(model=m,before=b,target=target,status='NO_THRESHOLD'));continue
            t,s=max(eligible,key=lambda a:(a[1]['selected'],a[1]['precision'])); a=stats(audit,t)
            thresholds.append(dict(model=m,before=b,target=target,threshold=t,status='AUDIT_PASS' if a['selected']>=30 and a['precision_wilson_lower']>=target else 'AUDIT_FAIL',**{'cal_'+k:v for k,v in s.items()},**{'audit_'+k:v for k,v in a.items()}))
        for _,h in g.groupby(pd.cut(g.proxy_score,[-np.inf,-2,-1,-.5,-.1,0,.1,.5,1,2,np.inf]),observed=True):
            bins.append(dict(model=m,before=b,n=len(h),min=h.proxy_score.min(),max=h.proxy_score.max(),event_rate=h.event.mean()))
    for name,rows in [('Correlation',metrics),('Thresholds',thresholds),('Score_Bins',bins)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    df.to_csv(out/'Paired_MLL.csv',index=False)
    print(pd.DataFrame(metrics).query("group == 'all'").to_string(index=False));print(pd.DataFrame(thresholds).to_string(index=False))

def run(root,maximum=512):
    import torch,transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    root=Path(root); pilot=root/'results/intervention_pilot_gen_v2';out=root/'results/mll_proxy_audit_v1';out.mkdir(parents=True,exist_ok=True)
    p=pilot/'Intervention_Judged.csv';stamp=json.loads((pilot/'Judging_Complete.json').read_text());assert stamp['sha256']==filehash(p)
    df=pd.read_csv(p,keep_default_na=False);assert len(df)==64512 and df.action_id.is_unique
    assert transformers.__version__=='4.57.3' and torch.cuda.is_available()
    frames=[]
    for m,(name,_,_,k) in MODELS.items():
        md,recs,hp,st,manifest=validate_inputs(root,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1',m)
        path=Path('/root/rlads_models')/name;model_identity(path,manifest,recs,m,st['dataset_sha256'])
        a=df[df.model==m].copy();assert set(a.id)<=set(md[md.split=='Train'].id)
        # Proportional stratified sample; preserve natural event prevalence.
        rng=np.random.default_rng(42); a=a.iloc[rng.permutation(len(a))];groups=['heldout','baseline_outcome','direction','sign','strength'];a['_rank']=a.groupby(groups).cumcount();a['_fraction']=(a._rank+.5)/a.groupby(groups).id.transform('size');a=a.sort_values('_fraction',kind='stable').head(4096).drop(columns=['_rank','_fraction']);a=a.merge(md[['id','group_id']],on='id',validate='many_to_one') if 'group_id' not in a else a
        bankpaths={ (int(l),h):pilot/'banks'/m/f'L{int(l):02d}_{h}.npz' for l,h in a[['layer','heldout']].drop_duplicates().itertuples(index=False,name=None)}
        sig=json.dumps([stamp['sha256'],filehash(Path(__file__)),a.action_id.tolist(),[filehash(p) for p in bankpaths.values()]],sort_keys=True);db=DB(out/f'{m}.sqlite',sig);done=db.read('actions')
        if len(done)<len(a):
            tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
            if tok.pad_token_id is None:tok.pad_token=tok.eos_token
            mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False)
            controller=PilotBatch(initial=4,maximum=maximum);banks={}
            for key,p in bankpaths.items():
                with np.load(p,allow_pickle=False) as z:banks[key]=(z['v'],z['n'])
            for (layer,rid),g in a.groupby(['layer','id']):
                pending=g[~g.action_id.isin(done)].to_dict('records')
                if not pending:continue
                r=recs[rid];engine=ScopeGPU(mod,tok,int(layer));engine.cache[rid]=engine.make_prefix([r])[0]
                def edit(z):
                    pos=scopes(k)[z['scope']];idx=tuple(p+k+3 for p in pos);v,n=banks[int(layer),z['heldout']];d=delta(v[int(z['direction'][1:])-1],n,idx,z['sign'],z['strength']);assert edit_key(m,layer,rid,pos,d)==z['edit_key'];return pos,d
                probe=[None,edit(pending[0])]; x,y=engine.parity_probe([r,r],probe);mode='partial' if np.max(np.abs(x-y))<=.02 else 'full';base=engine.score([r],[None],mode)[0]
                def fn(batch):return engine.score([r]*len(batch),[edit(z) for z in batch],mode)
                def commit(batch,values):
                    records=[(z['action_id'],dict(action_id=z['action_id'],base_mll=base,steered_mll=v,delta_mll=v-base,mll_mode=mode,parity_error=float(np.max(np.abs(x-y))),gold_token_count=len(r['gold_ids']))) for z,v in zip(batch,values)];db.commit([],records);done.update(records)
                run_adaptive(pending,lambda z:len(r['prompt_ids']),fn,commit,f'{m} L{layer}',controller,initial=len(done),total=len(a))
            del mod,engine;gc.collect();torch.cuda.empty_cache()
        assert len(done)==len(a);frames.append(a.merge(pd.DataFrame(done.values()),on='action_id',validate='one_to_one'));db.close() if hasattr(db,'close') else db.c.close()
    analyze(pd.concat(frames,ignore_index=True),out)
    dest=root.parent/'ProVAIL_MLL_Proxy_Audit_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.csv'):z.write(p,p.name)
    print(dest)
