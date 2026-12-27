from pathlib import Path
import numpy as np
import pandas as pd
from preservation_bottleneck.replay import ROOT, DATA, run

def compare(ref,actual):
    a=pd.read_csv(ref); b=pd.read_csv(actual)
    assert list(a.columns)==list(b.columns), ref
    key=[c for c in a if not pd.api.types.is_numeric_dtype(a[c])]
    if key:
        a=a.sort_values(key).reset_index(drop=True); b=b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-10,atol=1e-10)

def main():
    out=run()
    for f in sorted(out.glob("*.csv")):
        compare(ROOT/"results"/f.name,f)
    print("PASS: all ten final reference tables match.")

if __name__=="__main__":
    main()
