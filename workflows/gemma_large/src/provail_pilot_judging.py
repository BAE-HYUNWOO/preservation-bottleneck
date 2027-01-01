"""07: positive-only Python exact grading then audited DeepSeek, resumable."""
import concurrent.futures as cf
import fcntl,json,sqlite3,time
from pathlib import Path
import pandas as pd
from . import provail_pilot_design as D
from .provail_common import load_rows,digest,exact,outcome,JUDGE
from .provail_judging import JUDGE_VERSION,SYSTEM,judge_payload,request_judge,get_key,FatalJudgeError,parse_verdict

def positive_exact(row,response):
    v=exact(row,response)
    return v if v is not None and outcome(row["answerable"],v) in ("CorrectA","AbsU") else None

def run(root,output=None,workers=32):
    root=Path(root);D.verify_sources(root);out=Path(output or root/"results/intervention_pilot_gen_v2")
    lock=(out/"run.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        p=out/"Intervention_Acquisition.csv";stamp=json.loads((out/"Acquisition_Complete.json").read_text())
        if stamp["sha256"]!=D.filehash(p) or stamp["n"]!=64512:raise ValueError("Incomplete acquisition")
        df=pd.read_csv(p,keep_default_na=False)
        if not df.action_id.is_unique or len(df)!=stamp["n"]:raise ValueError("Invalid acquisition")
        rows={r["id"]:r for r in load_rows(root)}
        sig=D.sha([stamp,JUDGE,JUDGE_VERSION,SYSTEM,D.VERSION,D.filehash(Path(__file__))])
        db=D.DB(out/"judge.sqlite",sig)
        try:
            saved=db.read("edits");done=db.read("actions");waiting={};initial=len(done)
            bp=root/"results/baseline_v1/judging/judge_cache.sqlite"
            legacy={}
            if bp.exists():
                with sqlite3.connect(bp.resolve().as_uri()+"?mode=ro",uri=True) as c:
                    legacy={k:json.loads(v) for k,v in c.execute("SELECT key,result FROM cache")}
            def finish(key,val,actions,method,new=False):
                # Revalidate cached schema; never turn network/unparseable verdict into wrong.
                data=parse_verdict(json.dumps(val),rows[actions[0]["id"]]["answerable"])
                val={**val,**data};records=[]
                for a in actions:
                    state=outcome(rows[a["id"]]["answerable"],val["verdict"])
                    after=int(state in ("CorrectA","AbsU"));before=int(a["before"])
                    records.append((a["action_id"],dict(action_id=a["action_id"],judge_key=key,judged_outcome=state,
                        verdict=val["verdict"],reason=val["reason"],judge_method=method,returned_model=val.get("returned_model",""),
                        request_id=val.get("request_id",""),after=after,repair=int(not before and after),harm=int(before and not after),utility=after-before)))
                db.commit([(key,val)] if new else [],records);done.update(records)
                if new:saved[key]=val
            def add(key,payload,base,known,method):
                if key not in waiting:waiting[key]=[payload,[],known,method]
                waiting[key][1].append(base)
            for a in df[["id","response","before","action_id"]].to_dict("records"):
                if a["action_id"] in done:continue
                r=rows[a["id"]];response=a["response"];v=positive_exact(r,response)
                payload=judge_payload(r,response);k=digest([JUDGE_VERSION,JUDGE,SYSTEM,payload])
                if v:add("exact:"+k,payload,a,{"verdict":v,"reason":"Normalized positive exact match"},"python_exact")
                elif k in saved:add(k,payload,a,saved[k],"deepseek_resume")
                elif k in legacy:add(k,payload,a,legacy[k],"deepseek_baseline_cache")
                else:add(k,payload,a,None,"deepseek")
            errors=[];t=time.monotonic();last=initial
            for key,(payload,actions,known,method) in list(waiting.items()):
                if known is not None:
                    finish(key,known,actions,method,new=key not in saved);del waiting[key]
            print(f"JUDGE resolved={len(done)}/{len(df)} | pending unique API calls={len(waiting)} | workers={workers}",flush=True)
            def report():
                nonlocal last
                if len(done)-last>=100 or len(done)==len(df):
                    D.progress("JUDGE",len(done),len(df),t,initial,f"errors={len(errors)}");last=len(done)
            if waiting:
                api=get_key(root)
                # One real request before fan-out catches invalid model/auth/credits.
                key=next(iter(waiting));payload,actions,_,_=waiting[key]
                try:val=request_judge(api,payload);finish(key,val,actions,"deepseek",True);del waiting[key]
                except Exception as e:
                    D.atomic_csv(out/"Judging_Unresolved.csv",pd.DataFrame([{"action_id":a["action_id"],"error":str(e)} for a in actions]))
                    raise RuntimeError("Judge preflight failed; no fallback model") from e
                with cf.ThreadPoolExecutor(max_workers=workers) as pool:
                    iterator=iter(waiting.items());futures={}
                    def submit():
                        try:
                            k,(p,a,_,_)=next(iterator);futures[pool.submit(request_judge,api,p)]=(k,a);return True
                        except StopIteration:return False
                    for _ in range(workers):submit()
                    fatal=False
                    while futures:
                        ready,_=cf.wait(futures,timeout=20,return_when=cf.FIRST_COMPLETED)
                        if not ready:
                            D.progress("JUDGE",len(done),len(df),t,initial,f"inflight={len(futures)} errors={len(errors)}");continue
                        for f in ready:
                            k,a=futures.pop(f)
                            try:finish(k,f.result(),a,"deepseek",True)
                            except Exception as e:
                                errors.extend({"action_id":z["action_id"],"error":str(e)[:300]} for z in a)
                                fatal |= isinstance(e,FatalJudgeError)
                            if not fatal:submit()
                            report()
            error_map={e["action_id"]:e["error"] for e in errors}
            unresolved=[{"action_id":a,"error":error_map.get(a,"Not submitted / retry required")} for a in df.action_id if a not in done]
            D.atomic_csv(out/"Judging_Unresolved.csv",pd.DataFrame(unresolved,columns=["action_id","error"]))
            if len(done)!=len(df):raise RuntimeError(f"Incomplete judging {len(done)}/{len(df)}; rerun Notebook 07 (cached)")
            j=pd.DataFrame(done.values());res=df.merge(j,on="action_id",validate="one_to_one")
            assert (res.utility==res.repair-res.harm).all()
            D.atomic_csv(out/"Intervention_Judged.csv",res)
            D.atomic_json(out/"Judging_Complete.json",dict(n=len(res),sha256=D.filehash(out/"Intervention_Judged.csv"),acquisition=stamp,judge=JUDGE))
            return res
        finally:db.close()
    finally:lock.close()
