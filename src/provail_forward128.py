"""Runtime adapter: guarded forward-only batches, singleton decoding."""
import time,json,collections
from pathlib import Path
import numpy as np
from . import provail_external125 as X
Original=X.GPU
class Forward(Original):
    def event(self,label,**kw):
        print('[FORWARD128]',label,kw,flush=True)
        with (Path(X.C.ROOT)/'results/external125_v1/Forward128.jsonl').open('a') as f:f.write(json.dumps(dict(model=self.m,label=label,**kw))+'\n')
    def batched(self,label,jobs,fn,compare,save):
        groups=collections.defaultdict(list)
        for j in jobs:groups[(j.get('kind'),j.get('layer'),len(j.get('gold',[])))].append(j)
        cap=16; done=0; start=time.monotonic(); failures=[]; verified=set()
        for group in groups.values():
            group.sort(key=lambda j:len(j['p'])); i=0
            while i<len(group):
                b=group[i:i+cap]; size=len(b)
                try:
                    got=fn(b); assert len(got)==size
                    if size>1 and (size not in verified or done%128<size):
                        ref=[fn([j])[0] for j in b]; ok=all(compare(a,c) for a,c in zip(ref,got))
                        self.event(label,batch=size,guard=ok,done=done)
                        if not ok:cap=1;got=ref
                        else:verified.add(size)
                    save(b,got)
                except Exception as e:
                    self.clean(); self.event(label,batch=size,error=repr(e))
                    if size>1:cap=max(1,size//2);continue
                    try:save(b,fn(b))
                    except Exception as e2:failures.append(b[0]['key']);self.event(label,item=b[0]['key'],error=repr(e2))
                i+=size;done+=size
                if done%100<size or done==len(jobs):X.D.progress(label,done,len(jobs),start,0,f'batch={size} cap={cap}')
        if failures:raise RuntimeError(f'{label}: {len(failures)} unresolved items')
    def adapt(self,label,jobs,fn,cache=True,check=True):
        if self.m!='qwen' or not cache or getattr(fn,'__name__','') not in ('scores','calc128'):
            return super().adapt(label,jobs,fn,cache,check)
        pending=list({j['key']:j for j in jobs if j['key'] not in self.saved}.values())
        def save(b,v):
            pairs=[(j['key'],r) for j,r in zip(b,v) if j['key'] not in self.saved]
            if pairs:self.db.commit(pairs,[]);self.saved.update(pairs)
        def compare(a,b):
            keys=('mll',) if 'mll' in a else ('abs','ab')
            return all(np.isfinite(b[k]) and abs(a[k]-b[k])<=.025 for k in keys)
        self.batched(label,pending,fn,compare,save)
        values=[self.saved[j['key']] for j in jobs]
        # Re-evaluate near-leading screening candidates with singleton scoring.
        if label.startswith(('Lavi screen','CAA layer screen')):
            lavi=label.startswith('Lavi'); groups=collections.defaultdict(list)
            for i,j in enumerate(jobs):groups[(j['layer'],j.get('pos')) if lavi else (j['layer'],)].append(i)
            def score(ix):return np.mean([values[i]['abs'] if lavi else jobs[i]['s']*jobs[i]['polarity']*values[i]['ab'] for i in ix])
            best=max(map(score,groups.values())); close=[ix for ix in groups.values() if score(ix)>=best-.05]
            for ix in close:
                for i in ix:values[i]=fn([jobs[i]])[0]
            self.event(label,singleton_finalists=len(close),candidate_groups=len(groups))
        return values
    def featurebank(self,path,ids,resolve,norm=False):
        if self.m!='qwen':return super().featurebank(path,ids,resolve,norm)
        path.mkdir(parents=True,exist_ok=True)
        def dest(i):return path/(X.D.sha(i)+'.npy')
        jobs=[dict(key=i,p=resolve(i)) for i in dict.fromkeys(ids) if not dest(i).exists()]
        def fn(b):return self.features(b,norm)
        def compare(a,b):
            a=a.astype(np.float32);b=b.astype(np.float32)
            rel=np.linalg.norm(a-b,axis=-1)/np.maximum(np.linalg.norm(a,axis=-1),1e-8)
            return bool(np.isfinite(b).all() and np.max(rel)<=.01)
        def save(b,v):
            for j,z in zip(b,v):
                p=dest(j['key']);tmp=p.with_suffix('.tmp')
                with tmp.open('wb') as f:np.save(f,z,allow_pickle=False)
                tmp.replace(p)
        self.batched(path.name,jobs,fn,compare,save)
        return {i:np.load(dest(i),mmap_mode='r',allow_pickle=False) for i in ids}
    def mll(self,ids,rows):
        if self.m!='qwen':return super().mll(ids,rows)
        def calc128(batch):
            t=self.t;n=len(batch[0]['gold']); assert all(len(j['gold'])==n for j in batch)
            seq=[j['p']+j['gold'][:-1] for j in batch];w=max(map(len,seq));pad=self.tok.pad_token_id
            x=t.tensor([[pad]*(w-len(s))+s for s in seq],device='cuda');mask=t.tensor([[0]*(w-len(s))+[1]*len(s) for s in seq],device='cuda')
            with t.inference_mode():
                kwargs=dict(input_ids=x,use_cache=False,logits_to_keep=n)
                if len(batch)>1:kwargs.update(attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0))
                logits=self.model(**kwargs).logits.float(); gold=t.tensor([j['gold'] for j in batch],device='cuda')
                lp=logits.log_softmax(-1).gather(2,gold[:,:,None]).mean((1,2)).cpu().tolist()
            assert np.isfinite(lp).all();return [dict(mll=v) for v in lp]
        jobs=[]
        for i in ids:
            gold=self.recs[i].get('gold_ids') or self.tok.encode(rows[i]['gold_answer'],add_special_tokens=False)
            assert gold;jobs.append(dict(key='gold_mll:'+i,p=self.base(i),gold=gold))
        for i,v in zip(ids,self.adapt('MERA gold MLL',jobs,calc128)):self.recs[i]['mll']=v['mll']
def run(*args,**kwargs):
    X.GPU=Forward
    try:return X.run(*args,**kwargs)
    finally:X.GPU=Original
