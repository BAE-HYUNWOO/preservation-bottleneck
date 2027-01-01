import gc, hashlib, json, math, time, zipfile, os
from pathlib import Path
import h5py, numpy as np, pandas as pd, torch
from src.gemma_runtime import load_model, load_tokenizer, encode_prompt, generate_with_activations, pack_activations, unpack_activations
from src.provail_common import user_content
ROOT=Path('/root/autodl-tmp/preservation-bottleneck')
SPECS=[('core','data/splits98/Dataset.parquet',3600,'33a827c58673f3c8628dd804ae25431645d659f6a30b57eb772255f19550e221'),('external','data/extensions/final400/Dataset.parquet',800,'a062175dd433a968822d2b6eb2b80bb72c6c825d94785f4bda2d251d1000d5c0')]
BOUNDS=[512,1024,2048,4096,8192,16384,131072]
INITIAL=[64,32,16,4,4,1,1]
OUT=ROOT/'data/activations/gemma12b_stage10'
AUDIT=ROOT.parent/'Gemma12B_10_Baseline_Audit.zip'
SHAPE=(48,8,3840)
def sha(p):
    with open(p,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def cleanup():
    gc.collect(); torch.cuda.empty_cache()
def run():
    OUT.mkdir(parents=True,exist_ok=True)
    summary={'status':'FAIL','datasets':{},'storage':'BF16 bits in uint16','context_truncation':False}
    try:
        tok=load_tokenizer(); prepared=[]
        for name,rel,n,digest in SPECS:
            p=ROOT/rel; assert sha(p)==digest, p
            df=pd.read_parquet(p).sort_values('id').reset_index(drop=True)
            assert len(df)==n and df.id.is_unique
            rows=df.to_dict('records'); seq=[encode_prompt(tok,user_content(r)) for r in rows]
            prepared.append((name,digest,rows,seq))
        model=load_model(); total=torch.cuda.mem_get_info()[1]
        for name,digest,rows,seq in prepared:
            n=len(rows); path=OUT/(name+'.h5'); log=OUT/(name+'_batches.jsonl')
            ids=[str(r['id']) for r in rows]; lens=np.array([len(s) for s in seq]); assert max(lens)+64<=model.config.text_config.max_position_embeddings
            contract=json.dumps({'dataset_sha256':digest,'runtime_sha256':sha(ROOT/'src/gemma_runtime.py'),'model_config_sha256':sha(ROOT/'models/Gemma-3-12B-it/config.json'),'storage':'bf16_uint16','max_new_tokens':64,'suffix':[106,107,105,4368,107]},sort_keys=True)
            with h5py.File(path,'a') as f:
                if 'hidden_states' not in f:
                    assert not len(f.keys()), 'Incomplete HDF5 initialization; inspect before retry'
                    f.attrs['contract']=contract
                    f.create_dataset('id',data=ids,dtype=h5py.string_dtype('utf-8'))
                    f.create_dataset('hidden_states',shape=(n,*SHAPE),dtype='uint16',chunks=(1,*SHAPE))
                    f.create_dataset('records',shape=(n,),dtype=h5py.string_dtype('utf-8'))
                    f.create_dataset('done',data=np.zeros(n,dtype=bool)); f.flush()
                assert f.attrs['contract']==contract and f['id'].asstr()[:].tolist()==ids
                assert f['hidden_states'].shape==(n,*SHAPE) and f['hidden_states'].dtype==np.uint16
                done=f['done'][:]; start=time.monotonic()
                for j,hi in enumerate(BOUNDS):
                    lo=0 if j==0 else BOUNDS[j-1]
                    pending=sorted(np.flatnonzero((lens>lo)&(lens<=hi)&~done).tolist(),key=lambda i:(lens[i],ids[i]))
                    size=INITIAL[j]; stable=0; oom_seen=False; last_success=None
                    while pending:
                        # Conservative padded token ceiling; longest singleton always allowed.
                        k=min(size,len(pending),512)
                        while k>1 and k*(int(lens[pending[k-1]])+64)>32768: k-=1
                        ix=pending[:k]; t=time.monotonic(); torch.cuda.reset_peak_memory_stats(); result=None; failed=False
                        try:
                            result=generate_with_activations(model,tok,[seq[i] for i in ix]); torch.cuda.synchronize()
                        except torch.cuda.OutOfMemoryError:
                            failed=True
                        if failed:
                            del result; cleanup()
                            with log.open('a') as g: g.write(json.dumps({'status':'OOM','bucket':hi,'batch':k,'ids':[ids[i] for i in ix]})+'\n')
                            if k==1: raise RuntimeError('Singleton OOM: '+ids[ix[0]])
                            size=min(k-1,last_success or max(1,k//2)) if not oom_seen else max(1,int(k*.85)); oom_seen=True; stable=0; continue
                        h=result['hidden_states']; assert h.shape==(k,*SHAPE) and h.dtype==torch.bfloat16
                        packed=pack_activations(h); assert len(result['answers'])==k
                        peak=torch.cuda.max_memory_allocated()/total
                        for a,i in enumerate(ix):
                            assert torch.equal(unpack_activations(packed[a]),h[a].float())
                            rec={'id':ids[i],'benchmark':str(rows[i]['benchmark']),'split':str(rows[i].get('split','')),'answerable':bool(rows[i]['answerable']),'generated_answer':result['answers'][a],'generated_ids':result['generated_ids'][a].tolist(),'prompt_tokens':int(lens[i]),'batch_size':k,'padded_width':int(max(lens[ix]))}
                            f['hidden_states'][i]=packed[a]; f['records'][i]=json.dumps(rec,ensure_ascii=False)
                        f.flush(); f['done'][sorted(ix)]=True; f.flush(); done[ix]=True
                        with log.open('a') as g: g.write(json.dumps({'status':'PASS','bucket':hi,'batch':k,'ids':[ids[i] for i in ix],'peak_allocated_fraction':peak,'peak_reserved_fraction':torch.cuda.max_memory_reserved()/total,'seconds':time.monotonic()-t})+'\n')
                        del result,h,packed; pending=pending[k:]; last_success=k; stable+=1
                        if peak>=.90: size=max(1,int(k*.85)); stable=0
                        elif stable>=5: size=min(512,max(k+1,math.ceil(k*1.10))); stable=0
                        print(f'{name} {done.sum()}/{n} | B={k} | L={max(lens[ix])} | VRAM={peak:.1%}',flush=True)
                assert done.all()
                records=[]
                for i in range(n):
                    r=json.loads(f['records'].asstr()[i]); assert r['id']==ids[i]
                    assert torch.isfinite(unpack_activations(f['hidden_states'][i])).all()
                    records.append(r)
                pd.DataFrame(records).to_parquet(OUT/(name+'_generations.parquet'),index=False)
            summary['datasets'][name]={'items':n,'dataset_sha256':digest,'h5_sha256':sha(path),'complete':True}
        summary['status']='PASS'
    except BaseException as e:
        summary['error']=repr(e); raise
    finally:
        with zipfile.ZipFile(AUDIT,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('Summary.json',json.dumps(summary,indent=2))
            for p in OUT.glob('*_batches.jsonl'): z.write(p,p.name)
            for p in OUT.glob('*_generations.parquet'): z.write(p,p.name)
        print('[AUDIT]',AUDIT,flush=True)
