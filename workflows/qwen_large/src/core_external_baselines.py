"""Latest split adapter for external59. Independent preflight and resumable full runs."""
from pathlib import Path
import json, gc, time, traceback, zipfile, fcntl, sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
import h5py
from . import external_baseline_engine as E, provail_common as C, provail_judging as J
D=E.D
GOOD=E.GOOD
METHODS=tuple(m for m in E.METHODS if m!='MERA (adapted)')

def log_error(out,m,f,method,exc):
    with (out/'Errors.jsonl').open('a') as fp: fp.write(json.dumps(dict(model=m,heldout=f,method=method,error=repr(exc),traceback=traceback.format_exc()))+'\n')
    print('FAILED',m,f,method,repr(exc),flush=True)

class GPU(E.GPU):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.m=='llama' and 'date_string' in self.template_kwargs:
            self.tok.chat_template='{% set date_string = '+repr(self.template_kwargs['date_string'])+' %}\n'+self.tok.chat_template
    def adapt(self,label,jobs,fn,cache=True,check=True):
        vals={}; pending=[j for j in jobs if not cache or j['key'] not in self.saved]; start=time.monotonic(); failures=[]
        for n,j in enumerate(pending,1):
            for attempt in range(2):
                try:
                    v=fn([j])[0]
                    if cache:self.db.commit([(j['key'],v)],[]);self.saved[j['key']]=v
                    else:vals[j['key']]=v
                    break
                except Exception as exc:
                    self.clean()
                    if attempt==1:
                        failures.append(j['key']); print('ITEM FAILED',label,j['key'],repr(exc),flush=True)
            if n%100==0 or n==len(pending):D.progress(label,n,len(pending),start,0)
        if failures:raise RuntimeError(f'{label}: {len(failures)} unresolved items; cached successes preserved')
        return [(self.saved if cache else vals)[j['key']] for j in jobs]
    def featurebank(self,path,ids,resolve,norm=False):
        path.mkdir(parents=True,exist_ok=True)
        def one(batch):
            j=batch[0]; p=path/(D.sha(j['key'])+'.npy')
            if not p.exists():
                z=self.features(batch,norm)[0]
                with p.with_suffix('.tmp').open('wb') as fp:np.save(fp,z,allow_pickle=False)
                p.with_suffix('.tmp').replace(p)
            return [True]
        self.adapt(path.name,[dict(key=i,p=resolve(i)) for i in ids],one,cache=False)
        return {i:np.load(path/(D.sha(i)+'.npy'),mmap_mode='r') for i in ids}
    def mll(self,ids,rows):
        def calc(batch):
            j=batch[0]; p=j['p']; gold=j['gold']; t=self.t
            x=t.tensor([p+gold[:-1]],device='cuda');
            with t.inference_mode():
                logits=self.model(input_ids=x,use_cache=False,logits_to_keep=len(gold)).logits[0].float()
                lp=logits.log_softmax(-1).gather(1,t.tensor(gold,device='cuda')[:,None]).mean().item()
            assert np.isfinite(lp);return [dict(mll=lp)]
        jobs=[]
        for i in ids:
            gold=self.recs[i].get('gold_ids') or self.tok.encode(rows[i]['gold_answer'],add_special_tokens=False)
            assert gold;jobs.append(dict(key='gold_mll:'+i,p=self.base(i),gold=gold))
        for i,v in zip(ids,self.adapt('MERA gold MLL',jobs,calc)):self.recs[i]['mll']=v['mll']

class Hidden:
    def __init__(self,reg):
        self.files={};self.loc={}
        for p,z in reg.groupby('path'):
            h=h5py.File(p,'r');self.files[p]=h
            for r in z.itertuples():
                assert h['id'].asstr()[r.row]==r.id and h['done'][r.row];self.loc[r.id]=(p,int(r.row))
    def get(self,ids,l,pos):
        out=None
        for p,h in self.files.items():
            ix=[(self.loc[i][1],k) for k,i in enumerate(ids) if self.loc[i][0]==p];ix.sort()
            if not ix:continue
            a=np.asarray(h['hidden_states'][[r for r,k in ix],l,pos,:],np.float32)
            if out is None:out=np.empty((len(ids),)+a.shape[1:],np.float32)
            out[[k for r,k in ix]]=a
        return out
    def records(self):return {i:json.loads(self.files[p]['records'].asstr()[r]) for i,(p,r) in self.loc.items()}
    def close(self):
        for h in self.files.values():h.close()

def judge(root,dest,m,candidates,rows,base,db,workers):
    dest.mkdir(parents=True,exist_ok=True); waiting={}; keys=[]; cached=dict(db.execute('select k,v from judge'))
    def save(k,v):
        db.execute('insert or replace into judge values (?,?)',(k,json.dumps(v)));db.commit();cached[k]=json.dumps(v)
    for label,items in candidates.items():
        for i,z in items.items():
            r=rows[i];response=z['response'];payload=J.judge_payload(r,response);k=C.digest([J.JUDGE_VERSION,C.JUDGE,J.SYSTEM,payload]);keys.append((label,i,k,response))
            if k in cached:continue
            v=base.loc[i,'verdict'] if response==base.loc[i,'response'] else C.exact(r,response)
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
        v=json.loads(cached[k]) if k in cached else {};o=C.outcome(rows[i]['answerable'],v['verdict']) if v else 'Pending'
        result[label][i]=o;report.append(dict(candidate=label,id=i,response=response,outcome=o,judge_key=k,**v))
    D.atomic_csv(dest/'Judgments.csv',pd.DataFrame(report));D.atomic_json(dest/'Errors.json',errors)
    if any(r['outcome']=='Pending' for r in report):raise RuntimeError('Unresolved judgments; no selection or final metric on incomplete data')
    return result

def lavi(g,dest,f,tr,va,cal,rows,h):
    y=np.array([not rows[i]['answerable'] for i in tr]);vec=[]
    for l in range(len(g.layers)):
        x=h.get(tr,l,slice(-g.k,None));vec.append(x[y].mean(0)-x[~y].mean(0))
    sample=E.pick(va,rows,4);jobs=[]
    for l in range(len(g.layers)):
        for p in range(-g.k,0):
            for i in sample:jobs.append(dict(key=f'lavi-rank:{f}:{l}:{p}:{i}',p=g.base(i),kind='lavi',layer=l,pos=p,v=vec[l][p],s=1.))
    z=g.adapt('Lavi screen '+f,jobs,g.scores);acc={}
    for j,r in zip(jobs,z):acc.setdefault((j['layer'],j['pos']),[]).append(r['abs'])
    scores={k:float(np.mean(v)) for k,v in acc.items()};l,p=max(scores,key=lambda k:(scores[k],-k[0],k[1]));v=vec[l][p];assert np.linalg.norm(v)>1e-8
    t=E.roc_threshold([not rows[i]['answerable'] for i in cal],h.get(cal,l,p)@(v/np.linalg.norm(v)))
    D.atomic_csv(dest/'Lavi_Layer_Position_Screen.csv',pd.DataFrame([dict(layer=k[0],position=k[1],steering_score=s) for k,s in scores.items()]));np.save(dest/'Lavi_Vector.npy',v)
    return l,p,v,t

def run(root=C.ROOT,workers=32):
    root=Path(root);out=root/'results/external125_v1';out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);execute(root,out,workers)

def execute(root,out,workers):
    import torch
    paths=[root/'data/splits98/Dataset.parquet',root/'data/splits98/LODO_Split_Manifest.csv',root/'results/update99/Baseline_Judgments.csv',root/'results/update99/Hidden_Registry.csv']
    d=pd.read_parquet(paths[0]);mf=pd.read_csv(paths[1]);b=pd.read_csv(paths[2],keep_default_na=False);reg=pd.read_csv(paths[3]);assert len(d)==3600 and d.id.is_unique and len(b)==len(reg)==7200
    rows={r['id']:dict(r,answerable=bool(r['answerable']),original_gold_answers=[str(x) for x in C.list_value(r['original_gold_answers'])]) for r in d.to_dict('records')}
    prompts={p.stem:p.read_text().rstrip() for p in (root/'prompts/external_baselines').glob('*.txt')};assert set(prompts)=={'cot_reasoning','cot_extraction','p_true','caa_contrastive','lavi_abstention','mera_qa'}
    stamp=D.sha([*[D.filehash(p) for p in paths],D.filehash(Path(__file__)),D.filehash(Path(E.__file__)),D.filehash(Path(J.__file__)),prompts,[(p,Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in sorted(reg.path.unique())],torch.cuda.get_device_name(0)])
    mp=out/'Manifest.json'
    if mp.exists():
        import hashlib
        previous=json.loads(mp.read_text())['stamp']
        assert previous=='131c9858f695325b6bcec8a4ab2aa9952b90ed4d5239afcbad24b256f51fcfd2', 'Unexpected original manifest'
        assert hashlib.sha256((out/'Split_Manifest.csv').read_bytes()).hexdigest()=='29299ac6af39d1c292377cba17168edf034f29bedd8875998a6fb04dd83b0c6e', 'Original split manifest changed'
        pd.testing.assert_frame_equal(pd.read_csv(out/'Split_Manifest.csv'),mf)
        D.atomic_json(out/'Resume143_Provenance.json',dict(original_stamp=previous,current_stamp=stamp,policy='explicit resume across environment change; original cache namespace retained; MERA excluded'))
        stamp=previous
    else:D.atomic_json(mp,dict(stamp=stamp,policy='singleton, source-only, merged validation for steering, isolated preflight'))
    folds=sorted(mf.heldout.unique());assert len(folds)==4
    parts={f:{r:mf[(mf.heldout==f)&(mf.role==r)].id.tolist() for r in ['Train','Validation','Calibration','IID_Test','OOD_Test']} for f in folds}
    for f,p in parts.items():
        assert list(map(len,p.values()))==[1200,600,600,300,400] and len(set(sum(p.values(),[])))==3100
    D.atomic_csv(out/'Split_Manifest.csv',mf)
    # Validate archived completed outputs before resuming.
    import hashlib
    expected_completed = {'full/llama/musique/Ans._steer./Test_Results.csv': '4a0c2dab0e367b6b56872beeb38a2ebfaac513fb31e8135a55bcd37b18a75839', 'full/llama/musique/CAA/Test_Results.csv': '3af2ee7504bb594eb35947b4d88ed2419f7a3b072d4b8e0ea3e3d6f3d4e9f3f0', 'full/llama/musique/CoT/Test_Results.csv': '169463c861898b731c23a27dae67cc0811a57670056f743182e65651c55c4ada', 'full/llama/musique/Lavi_plus_HA/Test_Results.csv': '2a97a42b70513690d2e5806e96bd39a90e7e547cb8d05b9547ed7706443e943d', 'full/llama/musique/P(True)/Test_Results.csv': 'f953cd2213b03779db3a6f77110c47125d2b395cff1340ce3ecb198dee615830', 'full/llama/nq/Ans._steer./Test_Results.csv': '3c41956f5ef71a783a6c75b3bbce0a805cd6c00a0e03643e1bc99657af0ffbb1', 'full/llama/nq/CAA/Test_Results.csv': '5c4c378dedf9e93ef9ea47411fa944859e0d78c8877804bf38c8852cd9c82fe1', 'full/llama/nq/CoT/Test_Results.csv': '06e6ab2e9b75982845fe276b86d4bba39eafe2037179b571468c301bf088a8f9', 'full/llama/nq/Lavi_plus_HA/Test_Results.csv': '192e2586c87fb56b3b635f3544b7988852961e3fa52dbdb0f401b4e8b8ff31ff', 'full/llama/nq/P(True)/Test_Results.csv': 'dc937ebabfcf9f83ccadf8829b7f2a27fa0e84d08486179a2ffba7474c459fb1', 'full/llama/repliqa/Ans._steer./Test_Results.csv': '3b9a3f8ae15e1e79ccb11a9b8b28c81baaa739ce67ef579651bfcb526bd84cf8', 'full/llama/repliqa/CAA/Test_Results.csv': 'f047d389e42a1b5775290890799b9fb8b2f923b942b6d93e3fbaeba1e8b12503', 'full/llama/repliqa/CoT/Test_Results.csv': '2449e9db24cb680950c0f850997f1b8c2b2196e10de0f1c8db83546f31ced55d', 'full/llama/repliqa/Lavi_plus_HA/Test_Results.csv': '88d03a158893ed7d43fbade054acd36bad89205018aab4a978bb05e76fde68ef', 'full/llama/repliqa/P(True)/Test_Results.csv': 'a8dc4ab07a071adf3c00ab0bac96d04d776eeb36b9a5855dcd45597e56836795', 'full/llama/squad2/Ans._steer./Test_Results.csv': '65a429dff4c6a0b03672167d757e399d7ce4de44125c0e5dc7f67ac79ac84ee2', 'full/llama/squad2/CAA/Test_Results.csv': 'c90a6836cc2bde1f4e86bca0b1cb18cccda74be0d6994373772ce4f324fdc45e', 'full/llama/squad2/CoT/Test_Results.csv': '91a752ba65a087f4b8b3528022fbd5781de932bea955c1ba2a97f2693a964872', 'full/llama/squad2/Lavi_plus_HA/Test_Results.csv': '4c4cc8986764c988d7da318fb27510707f2c11372f2df65dffb220abac0b14f6', 'full/llama/squad2/P(True)/Test_Results.csv': '9a9dbb39d71c8faa52fbc20b23bbaca1e39122d3979c3c1e6939dd2300d78369', 'full/qwen/musique/Ans._steer./Test_Results.csv': 'f8eee67b6b35210aba8e96554779697ce09bdce7f9cfcc43579cb10462d99304', 'full/qwen/musique/CAA/Test_Results.csv': 'f5134c2ceb3f82960d068df8534f62ffe3a95c059b9a5e18ba426532675e15c2', 'full/qwen/musique/CoT/Test_Results.csv': '9d25f019d8b947e8febd47f6d30d040ef7b46deff4a3b42df91c730c803ffde5', 'full/qwen/musique/Lavi_plus_HA/Test_Results.csv': '574e3e8e1f933ddc64832a33d258b4466b478074ac9fe8bba1db35a6060fdf75', 'full/qwen/musique/P(True)/Test_Results.csv': 'e0a78c0cc46c1be74ebd17d6603c1671a7a32f370bb4d6a0667ba2ed72ae8c1a', 'full/qwen/nq/Ans._steer./Test_Results.csv': '2d1a196ba56c220070df91b3a0138a5b4db8492a5b601bf6c0755c9610d4e26c', 'full/qwen/nq/CAA/Test_Results.csv': 'c15c40391068ea0e5c40d020d7913b9d337348704e1439ddc5e3c823c9d2e47b', 'full/qwen/nq/CoT/Test_Results.csv': 'c2dc98d6b63cbac8517a7880da3a5e69ca63d325f7e9a8a085cea33658106bbe', 'full/qwen/nq/Lavi_plus_HA/Test_Results.csv': '3d54d740ba32b876e23787789a10330610a3fa41618136a18fec0af2b6fc12e4', 'full/qwen/nq/P(True)/Test_Results.csv': '3f0b874c61944627aa06c62a3755f239384504625b9689c4c2b718aaf8a68804', 'full/qwen/repliqa/Ans._steer./Test_Results.csv': '50d2338a8b4b5840e71372f84165fc430f57895c98f212b618878b7fd4dfc558', 'full/qwen/repliqa/CAA/Test_Results.csv': '756cb1ba651ceb959a0eaa8d6a42887645c3caf6c884b17d75b2f1bd97469dd1', 'full/qwen/repliqa/CoT/Test_Results.csv': '15d5488b161104740c7cedc89fd8e267b04d0e6700dd21df086f0eb6a949900f', 'full/qwen/repliqa/Lavi_plus_HA/Test_Results.csv': '80c80b937fdd257e65a9e263eb17c34b9966bcd1c577ad0400bdc3e477a09453', 'full/qwen/repliqa/P(True)/Test_Results.csv': 'ed13d124d9f488890a680a95dc276a4a2c5c42f41a775c091e82e3d7fe21d004', 'full/qwen/squad2/Ans._steer./Test_Results.csv': '9d277c5308fb101d5080926b8115f1fdf68bdd207dd5dd194f67cca3728dec0b', 'full/qwen/squad2/CoT/Test_Results.csv': '4e641e22e71f95c1abea290bddca7d820178a2167891adf358b2fda3cb3d42b9', 'full/qwen/squad2/Lavi_plus_HA/Test_Results.csv': '22d705d34c381f0ba636266e35fb4af1c5fd0dda55e5379e2c904012a671d692', 'full/qwen/squad2/P(True)/Test_Results.csv': '15cb94b024fcf7480eb71c6b318f7820a7d8965ec111c24b9958574b5d292495'}
    for rel,digest in expected_completed.items():
        p=out/rel
        assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==digest, f'Completed output changed: {rel}'
        a=pd.read_csv(p); f=p.parent.parent.name; m=p.parent.parent.parent.name
        assert len(a)==700 and a.id.is_unique and set(a.id)==set(parts[f]['IID_Test']+parts[f]['OOD_Test'])
        bb=b[b.model==m].set_index('id')
        assert all(a.before==a.id.map(bb.outcome)), f'Baseline changed: {rel}'
    passed={(m,k):True for m in ('llama','qwen') for k in METHODS}
    for phase in ('preflight','full'):
        for m in ('llama','qwen'):
            if m=='llama' or phase=='preflight':continue
            md=out/phase/m;md.mkdir(parents=True,exist_ok=True);g=h=db=jd=None
            try:
                base=b[b.model==m].set_index('id');h=Hidden(reg[reg.model==m]);recs=h.records();assert set(recs)==set(rows)==set(base.index)
                assert all(C.normalize(recs[i]['response'])==C.normalize(base.loc[i,'response']) for i in rows)
                db=D.DB(md/'cache.sqlite',D.sha([stamp,phase,m]));jd=sqlite3.connect(md/'judge.sqlite');jd.execute('create table if not exists judge(k text primary key,v text)');g=GPU(root,m,recs,1,prompts,db)
                for attempt in range(1 if phase=='preflight' else 2):
                    for f in (folds[:1] if phase=='preflight' else folds):
                        p=parts[f]
                        if phase=='preflight':p={r:E.pick(ids,rows,1) for r,ids in p.items()}
                        tr,va,cal=p['Train'],p['Validation'],p['Calibration'];merged=va+cal;test=p['IID_Test']+p['OOD_Test'];before=base.outcome.to_dict()
                        for method in METHODS:
                            if phase=='full' and not passed.get((m,method),False):continue
                            dest=md/f/method.replace(' ','_').replace('+','plus');dest.mkdir(parents=True,exist_ok=True);final=dest/'Test_Results.csv'
                            if final.exists():
                                old=pd.read_csv(final);assert set(old.id)==set(test) and len(old)==len(test)
                                if phase=='preflight':passed[m,method]=True
                                continue
                            try:
                                print('START',phase,m,f,method,flush=True);frozen={}
                                def grade(cands,stage):return judge(root,dest/stage,m,cands,rows,base,jd,workers)
                                def select(cands,ids):
                                    j=grade(cands,'Validation');return max(cands,key=lambda k:(sum(j[k][i] in GOOD for i in ids),-list(cands).index(k)))
                                if method=='CoT':result=g.cot(test,rows)
                                elif method=='P(True)':
                                    dev=tr+merged;pt=g.ptrue(dev+test,rows);scores={i:v['score'] for i,v in pt.items()};ts=[0.,1.000001]+sorted({scores[i] for i in dev if i in scores})
                                    def pred(i,t):return ('AbsA' if rows[i]['answerable'] else 'AbsU') if i in scores and scores[i]<t else before[i]
                                    t=max(ts,key=lambda t:(sum(pred(i,t) in GOOD for i in dev),-t));frozen={'threshold':t};result={i:E.hard(g,i,i in scores and scores[i]<t,pt.get(i,{}).get('extra',0)) for i in test}
                                elif method in ('Lavi + HA','Ans. steer.'):
                                    shared=md/f/'Lavi_shared';shared.mkdir(exist_ok=True);l,p0,v,t=lavi(g,shared,f,tr,va,cal,rows,h);frozen=dict(layer=l,position=p0,threshold=t)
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
                                else:
                                    g.mll(tr+merged,rows);bank=g.featurebank(md/'MERA_Norm_Hidden',tr+merged,g.base,True);l,w,bias=E.fit_mera(g,dest,tr,merged,bank)
                                    cand={str(s):g.edited('mera',f,merged,l,w,s,bias=bias) for s in E.ALPHAS};j=grade(cand,'Validation');k,gains,cutoff=E.safe_alpha([before[i] for i in merged],[[j[str(s)][i] for i in merged] for s in E.ALPHAS]);s=None if k is None else E.ALPHAS[k];frozen=dict(layer=l,alpha=s,gains=gains,cutoff=cutoff);result={i:g.baseline(i) for i in test} if s is None else g.edited('mera',f,test,l,w,s,bias=bias)
                                D.atomic_json(dest/'Frozen.json',frozen);D.atomic_csv(dest/'Generated.csv',pd.DataFrame([dict(id=i,**v) for i,v in result.items()]));j=grade({'test':result},'Test')['test'];records=[]
                                for role in ('IID_Test','OOD_Test'):
                                    for i in p[role]:
                                        v=result[i];records.append(dict(model=m,heldout=f,protocol=role,method=method,id=i,gold_a=rows[i]['answerable'],before=before[i],after=j[i],response=v['response'],flops=v['flops'],direct_flops=g.baseline(i)['flops'],prompt_tokens=v['prompt_tokens'],decode_tokens=v['decode_tokens']))
                                D.atomic_csv(final,pd.DataFrame(records));print('COMPLETE',phase,m,f,method,flush=True)
                                if phase=='preflight':passed[m,method]=True
                            except Exception as exc:log_error(out,m,f,phase+':'+method,exc);g.clean()
            except Exception as exc:log_error(out,m,'ALL',phase,exc)
            finally:
                if jd is not None:jd.close()
                if db is not None:db.close()
                if h is not None:h.close()
                del g;gc.collect();torch.cuda.empty_cache()
        D.atomic_json(out/'Preflight_Status.json',{m+':'+k:passed.get((m,k),False) for m in ('llama','qwen') for k in METHODS});summarize(root,out)

def summarize(root,out):
    from sklearn.metrics import f1_score
    paths=[p for p in (out/'full').glob('*/*/*/Test_Results.csv') if p.parent.name!='MERA_(adapted)'];frames=[pd.read_csv(p,keep_default_na=False) for p in paths];report=[]
    if frames:
        a=pd.concat(frames,ignore_index=True);assert not a.duplicated(['model','heldout','protocol','method','id']).any();D.atomic_csv(out/'Item_Results.csv',a)
        for key,z in a.groupby(['model','heldout','protocol','method']):
            assert len(z)==(300 if key[2]=='IID_Test' else 400);b=z.before.isin(GOOD);v=z.after.isin(GOOD);report.append(dict(zip(['model','heldout','protocol','method'],key),n=len(z),accuracy=100*v.mean(),macro_f1=100*f1_score(~z.gold_a.astype(bool),z.after.isin(E.ABS),average='macro',zero_division=0),repair=int((~b&v).sum()),harm=int((b&~v).sum()),relative_flops=z.flops.sum()/z.direct_flops.sum()))
        f=pd.DataFrame(report);f['net']=f.repair-f.harm;D.atomic_csv(out/'Fold.csv',f);main=f.groupby(['model','protocol','method'],as_index=False).agg(folds=('heldout','nunique'),accuracy=('accuracy','mean'),macro_f1=('macro_f1','mean'),repair=('repair','sum'),harm=('harm','sum'),net=('net','sum'),relative_flops=('relative_flops','mean'));D.atomic_csv(out/'MainTable_Partial.csv',main);D.atomic_csv(out/'MainTable.csv',main[main.folds==4])
    target=root.parent/'ProVAIL_125_External_Baselines_Audit.zip'
    with zipfile.ZipFile(target.with_suffix('.tmp'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob('*'):
            if p.suffix in ('.csv','.json','.jsonl'):z.write(p,p.relative_to(out))
        z.write(__file__,'src/core_external_baselines.py')
    target.with_suffix('.tmp').replace(target);print('COMPLETE METHOD-FOLDS',len(paths),'/40',target,flush=True)
