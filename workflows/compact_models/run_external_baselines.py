"""Run baseline-only variant without changing original source or cache namespace."""
from pathlib import Path
import sys, types
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
p=root/'src/external_baselines_full.py'
s=p.read_text()
start=s.index('                row,direction,n=S.load_direction(m,f)')
end=s.index('            frame=pd.DataFrame(output)',start)
s=s[:start]+s[end:]
s=s.replace("final=dest/'Generations.csv'", "final=dest/'Baseline_Generations.csv'")
s=s.replace("['heldout','id','method','strength']", "['heldout','id','method']")
s=s.replace("frame['generation_ids']=", "assert len(frame)==16000 and frame.groupby(['heldout','method']).size().eq(800).all();frame['generation_ids']=")
s=s.replace("Benchmark_Extension_23_400_Audit.zip", "Benchmark_Extension_31_Baselines_Audit.zip")
s=s.replace("('Generations.csv','Parity.json','Manifest.json')", "('Baseline_Generations.csv','Parity.json','Manifest.json')")
assert 'Oracle {f}' not in s and "final=dest/'Baseline_Generations.csv'" in s
mod=types.ModuleType('src._external_baselines31');mod.__file__=str(p);mod.__package__='src';sys.modules[mod.__name__]=mod
exec(compile(s,str(p),'exec'),mod.__dict__)
mod.run(root)
