import json, tempfile, unittest, sys
from types import SimpleNamespace
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from src.provail_common import *
from src.provail_acquisition import prepare_one, trim_generated, logical_flops, AdaptiveBatch, select_length_batch, execute_phase
from src.provail_judging import parse_verdict, judge_payload

class FakeTokenizer:
    def __init__(self,suffix): self.suffix=suffix
    def apply_chat_template(self,messages,tokenize,**kw):
        t="P"+messages[0]["content"]+"S"*self.suffix
        return self(t)["input_ids"] if tokenize else t
    def __call__(self,s,**kw):
        return {"input_ids":[ord(c) for c in s],"offset_mapping":[(i,i+1) for i in range(len(s))]}
    def convert_ids_to_tokens(self,ids): return [chr(i) for i in ids]

def fixture(a=True):
    return {"id":"x","benchmark":"squad2","context":"Paris is in France.","question":"Where?  ",
            "answerable":a,"original_gold_answers":["France","French Republic"],
            "gold_answer":"France" if a else "ABSTAIN"}

class Tests(unittest.TestCase):
    def test_exact(self):
        self.assertEqual(exact(fixture()," france "),"correct")
        self.assertEqual(exact(fixture(),"French Republic"),"correct")
        self.assertIsNone(exact(fixture(False),"France"))
        self.assertEqual(outcome(False,exact(fixture(False),"ABSTAIN")),"AbsU")
        self.assertEqual(outcome(True,exact(fixture(),"ABSTAIN")),"AbsA")
        self.assertIsNone(exact(fixture(),"France."))
        self.assertIsNone(exact(fixture(False),""))
    def test_judge(self):
        self.assertEqual(judge_payload(fixture(False),"France")["accepted_references"],["ABSTAIN"])
        self.assertEqual(parse_verdict('{"verdict":"wrong","reason":"x"}',False)["verdict"],"wrong")
        with self.assertRaises(ValueError): parse_verdict('{"verdict":"correct","reason":"x"}',False)
        with self.assertRaises(ValueError): parse_verdict('{"verdict":"maybe","reason":"x"}',True)
    def test_positions(self):
        for k,s in (("qwen",9),("llama",5)):
            x=prepare_one(FakeTokenizer(s),fixture(),k,s,1000)
            self.assertEqual(x["position_tokens"][:3],["r","e","?"])
            self.assertEqual(x["position_tokens"][3:],["S"]*s)
            self.assertEqual(x["positions"],list(range(len(x["prompt_ids"])-s-3,len(x["prompt_ids"]))))
        with self.assertRaises(AssertionError): prepare_one(FakeTokenizer(4),fixture(),"llama",5,1000)
    def test_eos(self):
        self.assertEqual(trim_generated([4,5,9,9],{9}),[4,5,9])
        self.assertEqual(trim_generated([4,5],{9}),[4,5])
    def test_pilot(self):
        rows=[{"id":f"{b}-{a}-{i}","benchmark":b,"answerable":a} for b in BENCHMARKS for a in (True,False) for i in range(250)]
        idx=pilot_indices(rows)
        self.assertEqual(len(set(idx)),40)
        self.assertEqual(set(Counter((rows[i]["benchmark"],rows[i]["answerable"]) for i in idx).values()),{5})
        self.assertEqual(idx,pilot_indices(rows))
    def test_batch_doubling_and_cap(self):
        c=AdaptiveBatch()
        observed=[]
        for _ in range(9):
            observed.append(c.cap); c.success(c.cap)
        self.assertEqual(observed,[4,8,16,32,64,128,256,512,512])
        self.assertEqual(c.mode,"doubling")
    def test_batch_rollback_and_gradual_recovery(self):
        c=AdaptiveBatch()
        for _ in range(3): c.success(c.cap)
        self.assertEqual(c.cap,32)
        self.assertEqual(c.oom(32),16)
        self.assertEqual(c.mode,"gradual")
        self.assertEqual(c.oom(16),14)
        for _ in range(3): self.assertEqual(c.success(14),14)
        self.assertEqual(c.success(14),16)
        self.assertEqual(c.oom(16),14)
        self.assertEqual(c.streak,0)
    def test_batch_oom_initial_and_partial(self):
        c=AdaptiveBatch()
        self.assertEqual(c.oom(4),2)
        self.assertEqual(c.oom(2),1)
        with self.assertRaises(RuntimeError): c.oom(1)
        c=AdaptiveBatch()
        self.assertEqual(c.success(2),4)
        self.assertEqual(c.oom(4),2)
        c=AdaptiveBatch()
        c.success(4); c.success(8)
        self.assertEqual(c.oom(8),4)  # same-sized length-limited OOM
    def test_batch_length_selection(self):
        prepared=[{"prompt_ids":[0]*n} for n in [100,120,500,510]]
        self.assertEqual(select_length_batch([0,1,2,3],prepared,512),[0,1])
        self.assertEqual(select_length_batch([2,3],prepared,1),[2])
        self.assertEqual(select_length_batch([],prepared,512),[])
    def test_phase_oom_retry_and_resume(self):
        class FakeOOM(Exception): pass
        fake_cuda=SimpleNamespace(get_device_properties=lambda _:SimpleNamespace(total_memory=100),
            reset_peak_memory_stats=lambda:None, empty_cache=lambda:None, max_memory_allocated=lambda:70)
        fake_torch=SimpleNamespace(cuda=fake_cuda,OutOfMemoryError=FakeOOM,inference_mode=nullcontext)
        prepared=[{"prompt_ids":[0]*100,"i":i} for i in range(24)]
        class FakeStore:
            def __init__(self):
                self.flags=[False]*24
                self.flags[0]=True
                self.committed=[]
            def done(self): return self.flags[:]
            def commit(self,idx,hs,recs):
                assert idx==recs
                assert not any(self.flags[i] for i in idx)
                for i in idx: self.flags[i]=True
                self.committed.extend(idx)
        store=FakeStore(); attempts=[]
        def fake_batch(model,tok,items,key):
            ids=[x["i"] for x in items]
            attempts.append(ids)
            if len(ids)>5: raise FakeOOM()
            return None,ids
        with patch.dict(sys.modules,{"torch":fake_torch}), patch("src.provail_acquisition.run_batch",side_effect=fake_batch), redirect_stdout(StringIO()):
            execute_phase(None,None,prepared,store,list(range(24)),"qwen","TEST")
        self.assertTrue(all(store.flags))
        self.assertEqual(store.committed,list(range(1,24)))
        self.assertEqual(attempts[0],list(range(1,5)))
        self.assertEqual(attempts[1],list(range(5,13))) # OOM at 8
        self.assertEqual(attempts[2],list(range(5,9))) # unchanged start, rollback to 4
    def test_store_if_available(self):
        try: import h5py
        except ImportError: self.skipTest("h5py unavailable")
        import numpy as np
        from src.provail_acquisition import Store
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.h5"
            rows=[{"id":"a"},{"id":"b"}]
            s=Store(path,rows,(2,2,3,4),"sig")
            x={"positions":[0,1,2],"gold_ids":[5],"gold_logp":[-1.]}
            s.commit([1],np.ones((1,2,3,4),dtype=np.float16),[x]);s.close()
            s=Store(path,rows,(2,2,3,4),"sig")
            self.assertEqual(s.done().tolist(),[False,True])
            s.validate([1],[{},x]);s.close()

if __name__=="__main__": unittest.main()
