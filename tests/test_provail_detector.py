import tempfile, unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from src.provail_detector import (configs,Config,partition,fold_specs,screen,select_layers,aggregate,fit_pack,predict,
    lda_fit_many,lr_fit,save_probe,load_probe,fit_final,evaluate_frozen,DOMAINS)
from src.provail_detector_metrics import threshold_ba,metrics,hard_abstention
from src.provail_detector_reporting import factor_table,report_all

def synthetic():
    rng=np.random.default_rng(42); rows=[]
    for d in DOMAINS:
        for split in ["Train","Validation","Test"]:
            for i in range(8):
                j=len(rows)
                rows.append(dict(id=str(j),benchmark=d,split=split,answerable=bool(i%2),group_id=str(j)))
    md=pd.DataFrame(rows); y=(~md.answerable.to_numpy()).astype(int)
    x=rng.normal(size=(len(md),2,5,9)).astype(np.float32)
    x[:,:,:,0]+=2*y[:,None,None]
    j=pd.DataFrame(dict(correct=np.where(y,y==0,True),outcome=np.where(y,"AnsU","CorrectA")))
    return x,md,j

class TestDetector(unittest.TestCase):
    def test_scope_semantics(self):
        cfg=list(configs(12)); d={c.scope:c.positions for c in cfg if c.family=="Mean LDA"}
        self.assertEqual(d["Q2"],(1,2)); self.assertEqual(d["T2"],(10,11))
        self.assertEqual(d["T"],tuple(range(3,12)));self.assertEqual(d["Q3+T"],tuple(range(12)))
        self.assertEqual(len({c.key for c in cfg}),len(cfg))
    def test_no_leak(self):
        x,m,j=synthetic()
        for outer,held,src,(tr,va,hv) in fold_specs(m):
            self.assertTrue((m.iloc[tr].split=="Train").all()); self.assertTrue((m.iloc[va].split=="Validation").all())
            self.assertTrue((m.iloc[hv].split=="Validation").all()); self.assertTrue((m.iloc[hv].benchmark==held).all())
            self.assertNotIn(held,set(m.iloc[tr].benchmark))
            if outer!="global":
                self.assertNotIn(outer,set(m.iloc[np.r_[tr,va,hv]].benchmark))
        m.loc[0,"group_id"]=m.loc[m.benchmark=="nq","group_id"].iloc[0]
        tr,va,hv=partition(m,("squad2","repliqa","musique"),"nq")
        self.assertNotIn(0,tr)
    def test_lr_fallback_no_convergence_warning(self):
        # Nearly separable, high-dimensional hidden states are a known failure
        # mode of liblinear(dual=True). The objective is still L2 logistic.
        rng=np.random.default_rng(912)
        n,d=80,256
        y=np.arange(n)%2
        x=rng.normal(size=(n,d)).astype(np.float64)
        x[:,0] += (y*2-1)*8
        w,b,mu,sd=lr_fit(x,y,1.0)
        self.assertTrue(np.isfinite(w).all())
        self.assertTrue(np.isfinite([b,mu,sd]).all())
        self.assertGreater(sd,0.)
        from sklearn.linear_model import LogisticRegression
        import warnings
        scale=max(float(np.sqrt(np.mean(x*x))),1e-12)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reference=LogisticRegression(C=1.0,solver="liblinear",dual=False,
                                         tol=1e-7,max_iter=10000).fit(x/scale,y)
        np.testing.assert_allclose(x@w+b,reference.decision_function(x/scale),
                                   atol=2e-3,rtol=2e-3)

    def test_lda_matches_primal(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(12,19));y=np.arange(12)%2
        w,b,a=lda_fit_many(x,y,["0.5"])["0.5"]
        m0=x[y==0].mean(0);m1=x[y==1].mean(0)
        z=x-np.where(y[:,None]==1,m1,m0); cov=z.T@z/len(x)
        expected=solve(.5*cov+.5*np.trace(cov)/19*np.eye(19),m1-m0)
        np.testing.assert_allclose(w,expected,rtol=1e-8,atol=1e-8)
    def test_metrics_and_ha(self):
        y=np.array([0,0,1,1]);s=np.array([.1,.2,.8,.9])
        t=threshold_ba(y,s);self.assertEqual(metrics(y,s,t)["ba"],1.)
        a,state,r,h=hard_abstention(y,[1,0,1,0],[1,1,0,0],["CorrectA","CorrectA","AnsU","AnsU"])
        self.assertEqual(r.sum(),1);self.assertEqual(h.sum(),1);self.assertEqual(list(state),["AbsA","CorrectA","AbsU","AnsU"])
    def test_layer_selected_from_source_only(self):
        f=pd.DataFrame([dict(outer="global",heldout="squad2",key="x",layer=0,source_val_auc=.9,auroc=.1),
                        dict(outer="global",heldout="squad2",key="x",layer=1,source_val_auc=.8,auroc=1.)])
        self.assertEqual(select_layers(f).iloc[0].layer,0)
    def test_end_to_end_synthetic_resume(self):
        x,m,j=synthetic()
        cs=[Config("Single LR","Q1",(2,),"0.1"),Config("ScoreMean LR","T",(3,4),"0.1"),Config("Mean LDA","T",(3,4),"OAS")]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            rows=screen(x,m,cs,out,workers=2)
            resumed=screen(x,m,cs,out,workers=2)
            pd.testing.assert_frame_equal(rows,resumed)
            sel=select_layers(rows);agg=aggregate(sel,"global")
            self.assertEqual(len(agg),3);self.assertTrue((agg.folds==4).all())
            for target in DOMAINS: self.assertTrue((aggregate(sel,target).folds==3).all())
            cfg=next(c for c in cs if c.key==agg.iloc[0].key)
            pack,ell,t,info=fit_final(x,m,cfg,DOMAINS)
            path=out/"probe.npz";save_probe(path,pack,ell,t,info)
            p=load_probe(path);np.testing.assert_allclose(predict(pack,x[:,ell]),predict(p,x[:,ell]))
            pred=evaluate_frozen(x,m,j,p,ell,t,"qwen","IID",None)
            self.assertEqual(len(pred),32)
            self.assertEqual(set(pred.id),set(m[m.split=="Test"].id))
            fac=factor_table(agg,"qwen",5)
            report_all(out,pred,fac,[])
            self.assertTrue((out/"overleaf/tables/detector_factors.tex").exists())

    def test_full_run_mocked_input(self):
        from unittest.mock import patch
        from src.provail_detector import run
        x,m,j=synthetic()
        cs=[Config("Single LR","Q1",(2,),"0.1"),Config("ScoreMean LR","T",(3,4),"0.1"),Config("Mean LDA","T",(3,4),"OAS")]
        def fake(root,model,dataset,base):
            return x,m,j,{"model":model,"version":"mock"}
        with tempfile.TemporaryDirectory() as tmp, patch("src.provail_detector.load_inputs",side_effect=fake), patch("src.provail_detector.configs",return_value=cs):
            root=Path(tmp)
            run(root=root,output=root/"out",workers=2,models=("qwen","llama"))
            out=root/"out"
            f=pd.read_csv(out/"Frozen_Selections.csv")
            self.assertEqual(len(f),10)
            p=pd.read_csv(out/"Frozen_Test_Predictions.csv")
            self.assertEqual(len(p),128)
            self.assertFalse(p.duplicated(["model","protocol","id"]).any())
            self.assertTrue((out/"complete.json").exists())
            run(root=root,output=root/"out",workers=2,models=("qwen","llama"))
            self.assertTrue((out/"complete.json").exists())

if __name__=="__main__":unittest.main()
