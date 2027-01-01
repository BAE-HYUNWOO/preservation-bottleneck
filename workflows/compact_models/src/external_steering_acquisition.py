"""Frozen external OOD steering; no fitting or target-label selection."""
import gc,json,hashlib,sqlite3,time,zipfile,os,fcntl
from pathlib import Path
import numpy as np,pandas as pd,h5py
from .preservation_bottleneck import adaptive as A, steering as S, activations as H
from .preservation_bottleneck.paths import ROOT,MODEL_ROOT
from .provail_common import MODELS
from .hidden_state_acquisition import AdaptiveBatch
from .provail_pilot_gpu import Engine
from .provail_final_intervention import heterogeneous
from .external_detector_transfer import boolean

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def run(root=ROOT):
    root=Path(root); out=root/'results/extensions/steering17';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out)

def execute(root,out):
    import torch,transformers
    from transformers import AutoTokenizer,AutoModelForCausalLM
    assert root==ROOT and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert transformers.__version__=='4.57.3'
    base=root/'results/extensions/baseline13'; dp=root/'results/extensions/detector15/Predictions.csv'; rp=base/'registry.csv'; det=pd.read_csv(dp,keep_default_na=False); reg=pd.read_csv(rp)
    assert len(det)==12352 and not det.duplicated(['model','heldout','id']).any()
    det['alert']=boolean(det.alert)
    frozen=root/'artifacts/frozen'; registry=json.loads((frozen/'Registry.json').read_text()); hashes={r['destination']:r['sha256'] for r in registry}
    stamp={str(p):sha(p) for p in (dp,rp,Path(__file__))}; plans=[]; edits={}; records={}; configs=[]
    for m in ('llama','qwen'):
        rr=reg[reg.model==m].sort_values('id'); ids=rr.id.tolist(); assert len(ids)==1544 and len(set(ids))==1544
        hp=base/m/'hidden_states.h5'; manifest=base/m/'complete.json'; stamp[str(manifest)]=sha(manifest); stamp[str(hp)]=[hp.stat().st_size,hp.stat().st_mtime_ns]
        records[m]={}
        with h5py.File(hp,'r') as h:
            assert h['done'][:].all() and h.attrs['signature']==json.loads(manifest.read_text())['signature']
            for r in rr.itertuples():
                assert h['id'].asstr()[r.row]==r.id; records[m][r.id]=json.loads(h['records'].asstr()[r.row])
        for f in ('musique','nq','repliqa','squad2'):
            folder=frozen/m
            for p in (folder/'adaptive/Frozen_Selections.csv',folder/'adaptive'/f/'Frozen_Predictor.joblib',folder/'directions/Directions.npz'):
                digest=sha(p); rel=str(p.relative_to(root)); assert rel not in hashes or hashes[rel]==digest,rel; stamp[rel]=digest
            row,bundle=A.load_predictor(m,f); _,v,n=S.load_direction(m,f); layer=int(row.layer); scope=row.scope; peak=float(row.peak); weight=float(row.weight); acts=np.asarray(bundle['actions'],float)
            assert np.array_equal(acts,np.asarray(json.loads(row.actions),float)) and len(acts)==int(row.K) and acts[0]==0 and acts[1]==peak
            assert int(bundle['layer'])==layer and bundle['scope']==scope
            X=H.pooled(m,ids,layer,scope,'mean',reg); chosen=A.predict(bundle,X); penalty=A.predict(bundle,X,weight,peak)
            pos=S.scopes(MODELS[m][3])[scope]; width=MODELS[m][3]+3
            for a in acts[1:]:
                d=S.delta(v,n,[p+width for p in pos],-1,float(a)); assert np.isfinite(d).all(); edits[m,f,float(a)]=(pos,d)
            g=det[(det.model==m)&(det.heldout==f)].set_index('id').loc[ids]; assert len(g)==1544
            for method, strengths in [('Fixed',np.full(len(ids),peak)),('Adaptive',chosen),('AdaptivePenalty',penalty)]:
                for rid,a,alert in zip(ids,strengths,g.alert):
                    a=float(a); assert a in acts
                    key=hashlib.sha256(json.dumps([m,f,rid,layer,scope,a]).encode()).hexdigest() if a else ''
                    plans.append(dict(model=m,heldout=f,id=rid,method=method,layer=layer,scope=scope,strength=a,alert=bool(alert),edit_key=key))
            configs.append(dict(model=m,heldout=f,layer=layer,scope=scope,peak=peak,weight=weight,actions=json.dumps(acts.tolist())))
            print('[PLAN]',m,f,'fixed',peak,'adaptive nonzero',int(np.count_nonzero(chosen)),flush=True)
    plan=pd.DataFrame(plans); assert len(plan)==37056 and not plan.duplicated(['model','heldout','id','method']).any()
    unique=plan[plan.strength.ne(0)].drop_duplicates('edit_key'); stamp['plan']=hashlib.sha256(plan.to_csv(index=False).encode()).hexdigest()
    mp=out/'Manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==stamp,'Inputs changed; preserve existing cache'
    else:mp.write_text(json.dumps(stamp,indent=2))
    plan.to_csv(out/'Policy_Plan.csv',index=False);pd.DataFrame(configs).to_csv(out/'Frozen_Configurations.csv',index=False)
    print('[PREFLIGHT PASS] unique generations',len(unique),flush=True)
    db=sqlite3.connect(out/'generation.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE IF NOT EXISTS gen(k TEXT PRIMARY KEY, result TEXT)');db.commit()
    try:
        done=dict(db.execute('SELECT k,result FROM gen'));assert set(done)<=set(unique.edit_key)
        for m in ('llama','qwen'):
            recs=records[m]; pending=unique[(unique.model==m)&~unique.edit_key.isin(done)].to_dict('records');pending.sort(key=lambda r:len(recs[r['id']]['prompt_ids']))
            if not pending:continue
            path=MODEL_ROOT/MODELS[m][0];tok=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
            if tok.pad_token_id is None:tok.pad_token=tok.eos_token
            model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda');model.requires_grad_(False);eng=Engine(model,tok)
            ctl=AdaptiveBatch(initial=4,maximum=512,stable_batches=4); i=0;recent=[]
            while i<len(pending):
                length=len(recs[pending[i]['id']]['prompt_ids']);batch=[]
                for r in pending[i:i+ctl.cap]:
                    if batch and len(recs[r['id']]['prompt_ids'])>length*1.25:break
                    batch.append(r)
                t=time.monotonic(); oom=False
                try:seq=heterogeneous(eng,batch,recs,[edits[m,r['heldout'],r['strength']] for r in batch])
                except torch.OutOfMemoryError:oom=True
                if oom:
                    gc.collect();torch.cuda.empty_cache();ctl.oom(len(batch));print('[OOM]',m,len(batch),'->',ctl.cap,flush=True);continue
                assert len(seq)==len(batch)
                vals=[(r['edit_key'],json.dumps(dict(response=tok.decode(s,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_ids=s))) for r,s in zip(batch,seq)]
                db.executemany('INSERT INTO gen VALUES (?,?)',vals);db.commit();done.update(vals);i+=len(batch);ctl.success(len(batch));recent.append((len(batch),time.monotonic()-t));recent=recent[-12:];rate=sum(n for n,t in recent)/max(sum(t for n,t in recent),1e-6)
                if i%100<len(batch) or i==len(pending):print(f'[GEN] {m} {i}/{len(pending)} | total {len(done)}/{len(unique)} | {rate:.2f}/s | ETA {(len(unique)-len(done))/rate/60:.1f}m | batch={len(batch)} next={ctl.cap}',flush=True)
            del eng,model,tok;gc.collect();torch.cuda.empty_cache()
        assert set(done)==set(unique.edit_key)
        gen=unique.copy();gen['response']=[json.loads(done[k])['response'] for k in gen.edit_key];gen['generation_ids']=[json.dumps(json.loads(done[k])['generation_ids']) for k in gen.edit_key];gen.to_csv(out/'Generations.csv',index=False)
        (out/'complete.json').write_text(json.dumps(dict(policies=len(plan),unique_generations=len(gen),training=False,threshold_tuning=False,direction='abstain',max_new_tokens=64),indent=2))
        audit=root.parent/'Benchmark_Extension_17_Audit.zip';tmp=audit.with_suffix('.tmp')
        with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
            for n in ('Policy_Plan.csv','Frozen_Configurations.csv','Generations.csv','Manifest.json','complete.json'):z.write(out/n,n)
        os.replace(tmp,audit);print('COMPLETE',audit,flush=True)
    finally:db.close()
