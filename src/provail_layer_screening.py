"""Source-validation grouped OOF steering-layer selection; no generation."""
from pathlib import Path
import gc,time,zipfile,json
import numpy as np
import pandas as pd
from . import provail_pilot_design as D, provail_pregen_predictors as P
from .provail_common import MODELS
from .provail_pregen_val_acquisition import validation_inputs,load_model_inputs,bank
from .provail_scope_core import scopes
from .provail_scope_gpu import ScopeGPU,run_adaptive
from .provail_layer_fast import acquire
from .provail_outcome_screening import validate_inputs

def rank(g):
    from sklearn.model_selection import GroupKFold
    from sklearn.ensemble import ExtraTreesRegressor
    rows=[]
    for (m,h,l),a in g.groupby(['model','heldout','layer']):
        for method in (*D.METHODS,'Unified w/o det.'):
            scope=D.scope_map(m,h)['Independent' if method=='Unified w/o det.' else method]
            b=a[a.scope==scope].copy().reset_index(drop=True)
            if method=='Gated': b=b[b.alert].reset_index(drop=True)
            if method=='HA+': b=b[~b.alert].reset_index(drop=True)
            if b.group_id.nunique()<3: raise ValueError(f'Insufficient groups {m,h,method}')
            X=P.matrix(b,method not in ('Independent','Unified w/o det.')); y=b.delta_mll.to_numpy(); pred=np.zeros(len(b))
            for tr,va in GroupKFold(3).split(X,y,b.group_id):
                est=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=8,max_features=.8,n_jobs=8,random_state=42).fit(X[tr],y[tr]);pred[va]=est.predict(X[va])
            b['pred']=pred; pick=b.loc[b.groupby('id').pred.idxmax()]; gain=np.where(pick.pred>0,pick.delta_mll,0)
            rows.append(dict(model=m,heldout=h,method=method,scope=scope,layer=l,questions=len(pick),oof_delta_mll=float(gain.mean()),oracle_delta_mll=float(b.groupby('id').delta_mll.max().clip(lower=0).mean()),selected=int((pick.pred>0).sum())))
    r=pd.DataFrame(rows); best=r.sort_values(['oof_delta_mll','layer'],ascending=[False,False]).drop_duplicates(['model','heldout','method']);return r,best

def run(root,maximum=1024):
    import torch,h5py
    from transformers import AutoModelForCausalLM,AutoTokenizer
    root=Path(root);out=root/'results/layer_screening_v1';out.mkdir(parents=True,exist_ok=True)
    v=validation_inputs(root,root/'results/detector_v4_joint',out/'Validation_Inputs.csv'); frames=[]
    for m,(name,nl,dim,k) in MODELS.items():
        md,recs,hp,stamp,manifest=validate_inputs(root,root/'data/splits/Final_Dataset.parquet',root/'results/baseline_v1',m)
        _,_,lookup=load_model_inputs(root,m); samples=[]
        for h,a in v[v.model==m].groupby('heldout'):
            # Balanced alert sampling ensures both gated policies have support.
            a=a.merge(md[['id','group_id']],on='id',validate='one_to_one'); parts=[z.sample(min(32,len(z)),random_state=42) for _,z in a.groupby('alert')]; b=pd.concat(parts); b=pd.concat([b,a[~a.id.isin(b.id)].sample(64-len(b),random_state=42)]);samples.append(b)
        s=pd.concat(samples,ignore_index=True);D.atomic_csv(out/f'{m}_Samples.csv',s)
        path=Path('/root/rlads_models')/name;tok=AutoTokenizer.from_pretrained(path,local_files_only=True);tok.pad_token=tok.pad_token or tok.eos_token
        mod=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');mod.requires_grad_(False)
        proj=np.random.default_rng(2026).normal(size=(dim,16)).astype(np.float32)/np.sqrt(dim)
        for l in sorted(set(range(0,nl,6)) | {int(p.stem.split("_L")[-1]) for p in out.glob(f"{m}_L[0-9][0-9].csv")}):
            dest=out/f'{m}_L{l:02d}.csv'
            if dest.exists():frames.append(pd.read_csv(dest));continue
            engine=ScopeGPU(mod,tok,l); rows=[]; edits={}; unique={}; banks={h:bank(root,m,h,l) for h in s.heldout.unique()}
            with h5py.File(hp,'r') as f:
                for r in s.to_dict('records'):
                    rid=r['id'];x=np.asarray(f['hidden_states'][lookup[rid],l],np.float32); vv,nn=banks[r['heldout']]
                    for scope in sorted(set(D.scope_map(m,r['heldout']).values())):
                        pos=scopes(k)[scope];idx=[p+k+3 for p in pos];z=x[idx];zn=np.linalg.norm(z,axis=-1);u=z/(zn[:,None]+1e-6);pr=(u@proj).mean(0)
                        for direction in D.DIRS:
                            vec=vv[int(direction[1:])-1];dot=(u*vec[idx]).sum(-1)
                            for sign in (-1,1):
                                for strength in D.STRENGTHS:
                                    d=D.delta(vec,nn,idx,sign,strength);key=D.edit_key(m,l,rid,pos,d);edits[key]=(pos,d);unique[key]=rid
                                    row=dict(r,layer=l,region=next(j for j,rg in enumerate(D.REGIONS[m]) if l in rg),scope=scope,direction=direction,sign=sign,strength=strength,edit_key=key,f_dot_mean=dot.mean(),f_dot_min=dot.min(),f_dot_max=dot.max(),f_norm=zn.mean(),f_qlen=len(pos),f_edit_norm=np.linalg.norm(d),f_prompt_len=len(recs[rid]['prompt_ids']));row.update({f'f_proj{j:02d}':p for j,p in enumerate(pr)});rows.append(row)
            base,values,mode=acquire(engine,recs,unique,edits,out,m,l,maximum)
            df=pd.DataFrame(rows);df['base_mll']=df.id.map(base);df['steered_mll']=df.edit_key.map(values);df['delta_mll']=df.steered_mll-df.base_mll;df['mll_mode']=df.id.map(mode);assert np.isfinite(df.delta_mll).all();D.atomic_csv(dest,df);frames.append(df);del engine,edits,rows;gc.collect();torch.cuda.empty_cache()
        del mod;gc.collect();torch.cuda.empty_cache()
    r,b=rank(pd.concat(frames,ignore_index=True));D.atomic_csv(out/'Layer_Rankings.csv',r);D.atomic_csv(out/'Frozen_Layers.csv',b);print(b.to_string(index=False));dest=root.parent/'ProVAIL_Layer_Screening_Results.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in [out/'Layer_Rankings.csv',out/'Frozen_Layers.csv',*out.glob('*_Samples.csv')]:z.write(p,p.name)
    print(dest)
