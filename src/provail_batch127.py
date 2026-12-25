"""Padding-free Qwen generation with exact-token guards. Runtime adapter for 125."""
import time,json,collections
from . import provail_external125 as X
Original=X.GPU
class Guarded(Original):
    def adapt(self,label,jobs,fn,cache=True,check=True):
        if self.m!='qwen' or not cache or getattr(fn,'__name__','')!='gen':
            return super().adapt(label,jobs,fn,cache,check)
        pending=[j for j in jobs if j['key'] not in self.saved]
        if not pending:return [self.saved[j['key']] for j in jobs]
        groups=collections.defaultdict(list)
        for j in pending:groups[(len(j['p']),j.get('limit',64),j.get('kind'),j.get('layer'))].append(j)
        def batches(size,items):
            for k in range(0,len(items),size):yield items[k:k+size]
        def equal(a,b):return a['generation_ids']==b['generation_ids'] and a['response']==b['response']
        def save(b,v):
            assert len(b)==len(v)
            pairs=[(j['key'],r) for j,r in zip(b,v)];self.db.commit(pairs,[]);self.saved.update(pairs)
        def event(**kw):
            print('[PARITY127]',label,kw,flush=True)
            from pathlib import Path
            p=Path(X.C.ROOT)/'results/external125_v1/Parity127.jsonl'
            with p.open('a') as f:f.write(json.dumps(dict(label=label,**kw))+'\n')
        start=time.monotonic();cap=1;done=0;failed=[]
        # Only identical-length batches: no left padding or position shifts.
        # Probe actual batch shapes; do not reuse a guard across intervention stages.
        for size in (2,3,4):
            candidates=[b for g in groups.values() for b in batches(size,g) if len(b)==size]
            if not candidates:break
            n=min(len(candidates),max(1,32//size));probe=[candidates[round(i*(len(candidates)-1)/max(1,n-1))] for i in range(n)]
            if sum(map(len,probe))<size:break
            try:
                matches=total=0;single_time=batch_time=0
                for b in probe:
                    t=time.monotonic();ref=[fn([j])[0] for j in b];single_time+=time.monotonic()-t
                    t=time.monotonic();got=fn(b);batch_time+=time.monotonic()-t
                    assert len(got)==len(ref);matches+=sum(equal(a,c) for a,c in zip(ref,got));total+=len(b);save(b,ref)
                event(batch=size,matches=matches,total=total,speedup=single_time/max(batch_time,1e-9))
                if matches!=total or single_time<=batch_time:break
                cap=size
            except Exception as e:
                self.clean();event(batch=size,error=repr(e));break
        done=sum(j['key'] in self.saved for j in pending);event(cap=cap,pending=len(pending),probe_saved=done)
        for g in groups.values():
            g=[j for j in g if j['key'] not in self.saved];i=0
            while i<len(g):
                b=g[i:i+cap]
                try:
                    got=fn(b);assert len(got)==len(b)
                    # Guard first batch of each length group and periodically thereafter.
                    if len(b)>1 and (i==0 or done%64<len(b)):
                        ref=[fn([j])[0] for j in b]
                        if not all(equal(a,c) for a,c in zip(ref,got)):
                            event(fallback=True,batch=len(b),length=len(b[0]['p']));cap=1;got=ref
                    save(b,got)
                except Exception as e:
                    self.clean()
                    if len(b)>1:cap=1;event(fallback=True,error=repr(e));continue
                    try:save(b,fn(b))
                    except Exception as e2:failed.append(b[0]['key']);event(item=b[0]['key'],error=repr(e2))
                i+=len(b);done+=len(b)
                if done%100<len(b) or done==len(pending):X.D.progress(label,done,len(pending),start,0,f'batch={cap}')
        if failed:raise RuntimeError(f'{label}: {len(failed)} unresolved items')
        return [self.saved[j['key']] for j in jobs]

def run(*args,**kwargs):
    X.GPU=Guarded
    try:return X.run(*args,**kwargs)
    finally:X.GPU=Original
