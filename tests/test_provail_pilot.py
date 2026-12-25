"""CPU tests. Set PROVAIL_AUDIT_DIR for additional real-audit checks."""
import json,os,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src import provail_pilot_design as D
from src.provail_pilot_judging import positive_exact
from src.provail_pilot_predictors import cv_indices,matrix,predict_family,evaluate_policy
from src.provail_scope_core import action_delta
from src.provail_acquisition import AdaptiveBatch

class PilotTests(unittest.TestCase):
    def test_delta(self):
        v=np.random.default_rng(32).normal(size=(12,16)).astype(np.float32);n=np.arange(12,dtype=np.float32)+1
        for sign in (-1,1):
            self.assertTrue(np.array_equal(D.delta(v,n,(0,2,11),sign,.75),action_delta(v,n,(0,2,11),sign)))
        self.assertTrue(np.allclose(D.delta(v,n,(0,2),1,1.25),-D.delta(v,n,(0,2),-1,1.25)))
    def test_judging(self):
        r=dict(answerable=True,gold_answer="Test Answer",original_gold_answers=["Alias"])
        self.assertEqual(positive_exact(r," alias "),"correct")
        self.assertIsNone(positive_exact(r,"ABSTAIN"))
        self.assertIsNone(positive_exact(r,"wrong"))
        r.update(answerable=False,gold_answer="ABSTAIN")
        self.assertEqual(positive_exact(r,"abstain"),"abstain")
        self.assertIsNone(positive_exact(r,"Alias"))
    def test_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"db"
            x=D.DB(p,"sig");x.commit([("e",{"mll":1.})],[("a",{"id":"a"})]);x.close()
            x=D.DB(p,"sig");self.assertEqual(x.read("actions"),{"a":{"id":"a"}});self.assertEqual(x.read("edits")["e"]["mll"],1.);x.close()
            with self.assertRaises(ValueError):D.DB(p,"changed")
    def test_adaptive(self):
        c=AdaptiveBatch(4,512);self.assertEqual(c.success(4),8);self.assertEqual(c.oom(8),4)
        for _ in range(1000):c.success(c.cap)
        self.assertEqual(c.cap,512)
    def test_cv_and_policy(self):
        from src.provail_pilot_predictors import FEATURES
        rng=np.random.default_rng(2);rows=[]
        for i in range(36):
            for j in range(4):
                state=list(D.QUOTAS)[i%5];before=state in ("CorrectA","AbsU");after=bool((i+j)%3)
                z={c:float(rng.normal()) for c in FEATURES}
                z.update(id=f"q{i}",group_id=f"g{i//2}",baseline_outcome=state,before=before,answerable=state in ("CorrectA","AbsA","WrongA"),utility=int(after)-int(before),score=float(i%5),threshold=2.,alert=i%5>=2,
                         delta_mll=float(rng.normal()),direction=D.DIRS[j],scope="T1",action_id=f"{i}:{j}")
                rows.append(z)
        d=pd.DataFrame(rows)
        for tr,va in cv_indices(d):self.assertFalse(set(d.iloc[tr].group_id)&set(d.iloc[va].group_id))
        a=matrix(d,False);v=d.copy();v["delta_mll"]=999;v["utility"]=999;v["score"]=999;v["alert"]=False;v["answerable"]=False
        self.assertTrue(np.array_equal(a,matrix(v,False)))
        pdirect,cv,ha=predict_family(d,"Linear",True)
        self.assertTrue(np.allclose(pdirect.sum(1),1))
        for m in D.METHODS:
            p=evaluate_policy(d,pdirect,ha,m,2.)
            self.assertEqual(len(p),36);self.assertTrue((p.actual_utility<=p.oracle).all())
            if m=="Gated":self.assertTrue(p.loc[~p.alert,"chosen"].eq("No-op").all())
            if m=="HA+":self.assertTrue(p.loc[p.alert,"chosen"].eq("HA").all())
    @unittest.skipUnless(os.environ.get("PROVAIL_AUDIT_DIR"),"audit ZIP contents not bundled")
    def test_real_audits(self):
        p=Path(os.environ["PROVAIL_AUDIT_DIR"])
        j=pd.read_csv(p/"design/Baseline_Judgments.csv")
        s=pd.read_csv(p/"design/Split_Manifest.csv")
        live=pd.read_csv(p/"intervention/results/detector_v4_joint/Split_Manifest.csv")
        pd.testing.assert_frame_equal(s,live)
        chosen=pd.read_csv(p/"scope/selected_scopes.csv")
        d=pd.read_csv(p/"design/Conditioned_Pairs.csv");d=d[d.direction.isin(D.DIRS)]
        recompute=[]
        for m,g in [("Independent/Unified",d),("Gated",d[d.alert]),("HA+",d[~d.alert])]:
            x=g.groupby(["model","heldout","scope"]).delta_mll.agg(["mean","size"]).reset_index();x["method"]=m
            recompute.append(x)
        x=pd.concat(recompute);old=pd.read_csv(p/"scope/scope_candidates.csv");z=x.merge(old,on=["model","heldout","scope","method"])
        self.assertEqual(len(z),312);self.assertTrue(np.allclose(z.mean_x,z.mean_y,atol=1e-12));self.assertTrue(z.size_x.eq(z.size_y).all())
        samples=[]
        for m,g in j.groupby("model"):
            for h in D.DOMAINS:
                a=D.select(g,m,h);self.assertEqual(len(a),64);self.assertEqual(len(set(a.id)),64)
                tr=s[(s.model==m)&(s.outer_target==h)&(s.role=="Train")]
                self.assertTrue(set(a.id)<=set(tr.id))
                self.assertFalse(set(a.group_id)&set(s[(s.model==m)&(s.outer_target==h)&(s.role!="Train")].group_id))
                for region,rr in enumerate(D.REGIONS[m]):self.assertTrue(set(a[f"layer{region}"])<=set(rr))
                lookup=chosen[(chosen.model==m)&(chosen.heldout==h)].set_index("method").scope.to_dict();sm=D.scope_map(m,h)
                self.assertEqual(lookup,{"Independent/Unified":sm["Independent"],"Gated":sm["Gated"],"HA+":sm["HA+"]})
                samples.append(a)
        a=D.actions(pd.concat(samples));self.assertEqual(len(a),64512)
        self.assertEqual(a.groupby("model").size().to_dict(),{"qwen":36864,"llama":27648})
        self.assertTrue(a.groupby(["model","heldout","id"]).layer.nunique().eq(3).all())
        print("REAL AUDIT: 312 scope candidates matched; 512 fold-question draws; 64,512 actions; source-only")

if __name__=="__main__":unittest.main()
