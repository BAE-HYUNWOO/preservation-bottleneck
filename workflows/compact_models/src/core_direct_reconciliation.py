from pathlib import Path
import json, zipfile
import pandas as pd
import h5py
from . import provail_common as C, hidden_state_acquisition as A, provail_judging as J

def run(root=C.ROOT):
    root=Path(root); d=root/'data/splits98'; out=root/'results/update99'; out.mkdir(parents=True,exist_ok=True)
    old=pd.concat([pd.read_parquet(root/'data/splits/Final_Dataset.parquet'),pd.read_parquet(root/'data/others88/Dataset.parquet')]); final=pd.read_parquet(d/'Dataset.parquet'); new=pd.read_parquet(d/'New_Items.parquet'); base=pd.read_csv(d/'Base_Split.csv'); manifest=pd.read_csv(d/'LODO_Split_Manifest.csv')
    assert len(final)==3600 and final.id.is_unique and set(final.id)==set(base.id)
    removed=old[~old.id.isin(final.id)]; assert len(removed)==len(new)==110 and set(new.id)==set(final.id)-set(old.id)
    removed.to_parquet(out/'Removed_Items.parquet',index=False)
    assert set(removed.benchmark)==set(new.benchmark)=={'squad2'}
    fields={'id','benchmark','context','question','answerable','gold_answer','original_gold_answers','split','cv_fold','context_id','group_id'}
    rows=[]
    for r in new.sort_values('id').to_dict('records'):
        r={k:r[k] for k in fields}; r['answerable']=bool(r['answerable']); r['cv_fold']=int(r['cv_fold']); r['original_gold_answers']=list(dict.fromkeys(str(x) for x in C.list_value(r['original_gold_answers']) if str(x).strip())); assert (r['gold_answer']=='ABSTAIN')== (not r['answerable']); rows.append(r)
    from transformers import AutoTokenizer, AutoConfig
    for m,(name,l,w,suffix) in C.MODELS.items():
        p=Path('/root/rlads_models')/name; tok=AutoTokenizer.from_pretrained(p,local_files_only=True,use_fast=True); cfg=AutoConfig.from_pretrained(p,local_files_only=True)
        for r in rows: A.prepare_one(tok,r,m,suffix,cfg.max_position_embeddings)
        print('PREFLIGHT PASS',m,len(rows),flush=True)
    # Audit explicit metadata only; do not infer topics.
    meta=final.merge(base[['id','base_role','ood_selected']],on='id',validate='one_to_one'); reports=[]
    for b,g in meta.groupby('benchmark'):
        for col in ['topic','category','hop','num_hops','title','question_type']:
            if col in g and g[col].notna().any():
                for role,t in g.groupby('base_role'):
                    for k,n in t[col].astype(str).value_counts().items(): reports.append(dict(benchmark=b,field=col,role=role,value=k,n=n))
    pd.DataFrame(reports,columns=['benchmark','field','role','value','n']).to_csv(out/'Category_Balance.csv',index=False)
    original_a,original_j=A.load_rows,J.load_rows
    try:
        A.load_rows=J.load_rows=lambda *args,**kwargs: rows
        A.run_acquisition(root=root,dataset_path=d/'New_Items.parquet',output_dir=out,models=('llama','qwen'))
        J.run_judging(root=root,dataset_path=d/'New_Items.parquet',output_dir=out,workers=32,models=('llama','qwen'))
    finally: A.load_rows,J.load_rows=original_a,original_j
    prior=pd.read_csv(root/'results/restart90_v1/Baseline_Judgments.csv',keep_default_na=False); fresh=pd.read_csv(out/'judging/Baseline_Judgments.csv',keep_default_na=False)
    merged=pd.concat([prior[prior.id.isin(final.id)],fresh],ignore_index=True); assert len(merged)==7200 and not merged.duplicated(['model','id']).any()
    registry=[]
    set_active=set(final.id)
    for m in C.MODELS:
        assert set(merged.loc[merged.model==m,'id'])==set(final.id)
        for folder in [root/'results/baseline_v1',root/'results/others88_hidden_only',out]:
            p=folder/m/'hidden_states.h5'
            with h5py.File(p,'r') as h:
                for i,(id,done) in enumerate(zip(h['id'].asstr()[:],h['done'][:])):
                    if id in set_active: assert done; registry.append(dict(model=m,id=id,path=str(p),row=i))
    reg=pd.DataFrame(registry); assert len(reg)==7200 and not reg.duplicated(['model','id']).any()
    merged=merged.drop(columns=['split'],errors='ignore').merge(base[['id','base_role']],on='id',validate='many_to_one').rename(columns={'base_role':'split'})
    merged.to_csv(out/'Baseline_Judgments.csv',index=False); reg.to_csv(out/'Hidden_Registry.csv',index=False)
    with zipfile.ZipFile(root.parent/'ProVAIL_99_Update_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['Baseline_Judgments.csv','Hidden_Registry.csv','Category_Balance.csv','Removed_Items.parquet']: z.write(out/name,name)
        z.write(d/'Base_Split.csv','Base_Split.csv')
    print('COMPLETE',root.parent/'ProVAIL_99_Update_Audit.zip',flush=True)
