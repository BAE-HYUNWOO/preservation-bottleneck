import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import pandas as pd
from verify_results import replay
class TestReplay(unittest.TestCase):
    def test_weighted_repair(self):
        d=pd.DataFrame(dict(answerable=[True,False],correct=[True,True],baseline_correct=[True,False],outcome=["CorrectA","AbsU"],baseline_outcome=["CorrectA","AnsU"],repair=[False,True],harm=[False,False],decision_answer=[True,False],weight=[1.,.25],external=[False,True],flops=[1.,2.]))
        s=replay(d)
        self.assertEqual(s["effective_n"],1.25)
        self.assertEqual(s["accuracy"],100.)
        self.assertEqual(s["repair"],.25)
        self.assertEqual(s["decision_macro_f1"],100.)
if __name__=="__main__":unittest.main()
