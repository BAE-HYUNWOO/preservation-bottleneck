import importlib.util, json, math, tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.provail_scope_core import *
from src.provail_scope_screening import plan,latex,report
from src.provail_scope_gpu import length_batches

class ScopeTests(unittest.TestCase):
    def make_meta(self):
        rows=[]
        for b in DOMAINS:
            for split in ["Train","Validation","Test"]:
                for a in [False,True]:
                    for i in range(30):
                        rid=f"{b}_{split}_{a}_{i}"
                        rows.append(dict(id=rid,benchmark=b,split=split,group_id=rid,
                           answerable=a,outcome=("CorrectA" if i%3==0 else "WrongA" if i%3==1 else "AbsA") if a else ("AbsU" if i%2==0 else "AnsU")))
        md=pd.DataFrame(rows);md["before"]=md.outcome.isin(["CorrectA","AbsU"])
        return md
    def test_102b_events(self):
        for b in [0,1]:
            for d in [-1,-.051,-.05,0,.05,.051,1]:
                self.assertEqual(event(b,d),int(not b and d>.05)-int(b and d<-.05))
    def test_scopes(self):
        self.assertEqual(len(scopes(9)),15);self.assertEqual(len(scopes(5)),11)
        self.assertEqual(scopes(9)["Q2"],(-11,-10))
        self.assertEqual(scopes(5)["Q3+T"],tuple(range(-8,0)))
        self.assertEqual(4*128*16*(len(scopes(9))+len(scopes(5))),212992)
    def test_folds(self):
        md=self.make_meta();f=folds(md)
        for h,(tr,ids) in f.items():
            va=md.set_index("id").loc[ids]
            self.assertEqual(len(va),128);self.assertNotIn(h,va.benchmark.tolist())
            self.assertTrue(va.split.eq("Validation").all())
            self.assertTrue(md.iloc[tr].split.eq("Train").all())
            self.assertNotIn(h,md.iloc[tr].benchmark.tolist())
            self.assertTrue(set(va.groupby(["benchmark","answerable"]).size())<={21,22})
            self.assertFalse(set(md.iloc[tr].group_id)&set(va.group_id))
            self.assertEqual(ids,folds(md)[h][1])
        # A source Validation group shared with target is excluded even across dataset names.
        h=DOMAINS[0];rid=f[h][1][0]
        md.loc[md.id==rid,"group_id"]=md.loc[(md.benchmark==h)&(md.split=="Validation"),"group_id"].iloc[0]
        self.assertNotIn(rid,folds(md)[h][1])
    def test_direction_parity_with_legacy_equations(self):
        from sklearn.linear_model import LogisticRegression
        import inspect
        md=self.make_meta();tr=folds(md)[DOMAINS[0]][0];meta=md.iloc[tr]
        x=np.random.default_rng(4).normal(size=(len(tr),3,12)).astype(np.float32)
        v,n,s,g=direction_bank(x,meta)
        self.assertEqual(v.shape,(8,3,12));np.testing.assert_allclose(np.linalg.norm(v,axis=-1),1,atol=1e-6)
        np.testing.assert_allclose(n,np.median(np.linalg.norm(x,axis=-1),axis=0))
        ds=meta.benchmark.to_numpy(); y=meta.answerable.to_numpy(bool); beh=meta.outcome.map(BEHAVIOR).to_numpy()
        ans=np.char.startswith(beh.astype(str),"Ans")
        success=np.isin(beh,["AnsA-C","AbsU"])
        pairs=[(y,~y),(ans,~ans),(success,~success),(beh=="AbsU",beh=="AnsU"),
               (beh=="AnsA-C",beh=="AbsA"),(beh=="AnsA-C",beh=="AnsA-I")]
        for i,(pos,neg) in enumerate(pairs):
            w=np.zeros_like(x[0])
            for dom in sorted(set(ds)):
                a=(ds==dom)&pos;b=(ds==dom)&neg
                if min(a.sum(),b.sum())>=5:w+=x[a].mean(0)-x[b].mean(0)
            w/=np.linalg.norm(w,axis=-1,keepdims=True)
            np.testing.assert_allclose(v[i],w,atol=1e-6)
        yy=1-y.astype(int)
        for j in range(3):
            X=x[:,j];sd=np.maximum(X.std(0),.001);Z=(X-X.mean(0))/sd
            d=Z[yy==1].mean(0)-Z[yy==0].mean(0)
            var=(Z[yy==1].var(0)+Z[yy==0].var(0))/2
            w=d/(.5*var+.5)/sd;w/=np.linalg.norm(w)
            np.testing.assert_allclose(v[6,j],w,atol=1e-6)
            kwargs={"alpha":100.} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C":.01}
            lr=LogisticRegression(max_iter=500,solver="lbfgs",**kwargs).fit(Z,yy)
            w=(lr.coef_[0]/sd).astype(np.float32);w/=np.linalg.norm(w)
            np.testing.assert_allclose(v[7,j],w,atol=1e-6)
    def test_action_scaling(self):
        v=np.ones((12,4),np.float32)/2;n=np.arange(1,13,dtype=np.float32)
        p=(-3,-2,-1);a=action_delta(v,n,p,-1)
        expected=np.stack([v[j]*np.float32(-.75*float(n[j])/np.sqrt(3)) for j in p])
        np.testing.assert_array_equal(a,expected)
        self.assertEqual(action_key('a',p,a),action_key('a',p,a.copy()))
        self.assertNotEqual(action_key('a',p,a),action_key('a',p,-a))
    def test_plan_dedup_and_count(self):
        md=self.make_meta();f=folds(md)
        recs={rid:{"mll":-2.0} for rid in md.id}
        # Artificial identical directions/folds force exact dedup.
        banks={h:(np.ones((8,8,2),np.float32),np.ones(8,np.float32)) for h in DOMAINS}
        jobs,p=plan(md,recs,"llama",4,f,banks,5)
        self.assertEqual(len(p),90112);self.assertLess(len(jobs),len(p))
        self.assertFalse((p.benchmark==p.heldout).any())
        p["delta_mll"]=.1;p["event"]=[event(b,d) for b,d in zip(p.before,p.delta_mll)]
        fo,ma,di,sel,desc=summarize(p)
        self.assertTrue(fo.N.eq(2048).all());self.assertTrue(ma.N.eq(8192).all())
        self.assertEqual(len(sel),4)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);report(d,[p],{"llama":[4]})
            self.assertTrue((d/"Table10_Scope_Screening.csv").exists())
            tex=(d/"overleaf/tables/pilot_scope.tex").read_text()
            self.assertIn(r"\label{tab:pilot_scope}",tex);self.assertIn("Llama-3.2-3B (layer 4)",tex)
            self.assertEqual(tex.count(" & "),15*8+8+2)
    def test_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cache.sqlite"
            c=Checkpoint(p,"sig");c.commit([("a",-.1)]);c.close()
            c=Checkpoint(p,"sig");self.assertEqual(c.read(),{"a":-.1});c.commit([("b",-.2)]);c.close()
            with self.assertRaises(ValueError):Checkpoint(p,"bad")
            c=Checkpoint(p,"sig");self.assertEqual(len(c.read()),2);c.close()
    def test_existing_adaptive_batch(self):
        try:
            from src.provail_acquisition import AdaptiveBatch
        except ImportError:
            self.skipTest("baseline module only installed in AutoDL")
        c=AdaptiveBatch(initial=4,maximum=512,stable_batches=4)
        self.assertEqual(c.success(4),8)
        self.assertEqual(c.success(8),16)
        self.assertEqual(c.oom(16),8)
        for _ in range(3):self.assertEqual(c.success(8),8)
        self.assertEqual(c.success(8),9)
        self.assertEqual(c.oom(9),8)
        for _ in range(1000):c.success(c.cap)
        self.assertEqual(c.cap,512)

    def test_length_buckets(self):
        ctrl=type("C",(),{"cap":512})()
        self.assertEqual(length_batches([100,110,125,126,150],lambda x:x,ctrl),[100,110,125])

@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),"optional torch/Transformers not installed here")
class TinyBackboneTests(unittest.TestCase):
    def test_tiny_qwen_and_llama(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM,LlamaConfig,LlamaForCausalLM
        from src.provail_scope_gpu import ScopeGPU
        torch.manual_seed(42)
        for C,M in ((Qwen3Config,Qwen3ForCausalLM),(LlamaConfig,LlamaForCausalLM)):
            cfg=C(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=3,
                  num_attention_heads=4,num_key_value_heads=2,head_dim=8,max_position_embeddings=128,
                  pad_token_id=0,bos_token_id=1,eos_token_id=2)
            cfg._attn_implementation="sdpa"
            model=M(cfg).eval()
            e=ScopeGPU(model,type("Tok",(),{"pad_token_id":0})(),1)
            r=[dict(id="a",prompt_ids=[1,5,6,7,8],gold_ids=[10,11]),
               dict(id="b",prompt_ids=[1,3,4,5,6,7,8],gold_ids=[12])]
            e.cache=dict(zip([v["id"] for v in r],e.make_prefix(r)))
            edits=[((-1,),np.full((1,32),.2,np.float32)),((-3,-2),np.full((2,32),-.1,np.float32))]
            for ed in ([None,None],edits):
                a,b=e.parity_probe(r,ed);np.testing.assert_allclose(a,b,atol=1e-5)
            # Prefix reuse when an ID appears multiple times in the same batch.
            a,b=e.parity_probe([r[0],r[0],r[1]],[edits[0],None,edits[1]])
            np.testing.assert_allclose(a,b,atol=1e-5)

if __name__=="__main__":unittest.main()
