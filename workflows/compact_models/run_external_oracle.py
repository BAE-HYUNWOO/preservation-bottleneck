from pathlib import Path
import sys, types
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
p=root/'src/external_baselines_full.py'
s=p.read_text()
# Keep manifest, cache keys, source path and model initialization identical.
start=s.index('            for f in sorted(mf.heldout.unique()):')
end=s.index('            # Switch to target prompt date',start)
s=s[:start]+s[end:]
start=s.index('            cot=g.cot(ids,rows);pt=g.ptrue(ids,rows)')
end=s.index('                row,direction,n=S.load_direction(m,f)',start)
s=s[:start]+"            sets=pd.read_csv(root/f'results/bidirectional152_{m}_v1/Oracle_Action_Sets.csv'); prior_m=prior[(prior.model==m)&prior.id.isin(ids)]\n            for f in sorted(mf.heldout.unique()):\n"+s[end:]
s=s.replace("final=dest/'Generations.csv'", "final=dest/'Oracle_Generations.csv'")
s=s.replace("(dest/'Parity.json').write_text(json.dumps(checks,indent=2))", "(dest/'Oracle_Parity.json').write_text(json.dumps(checks,indent=2))")
s=s.replace("frame['generation_ids']=", "assert len(frame)==800*sum(len(json.loads(a)) for a in sets.loc[sets.method=='Bidirectional_full','actions']);assert frame.groupby(['heldout','strength']).size().eq(800).all();frame['generation_ids']=")
s=s.replace('Benchmark_Extension_23_400_Audit.zip','Benchmark_Extension_34_Oracle_Audit.zip')
s=s.replace("('Generations.csv','Parity.json','Manifest.json') or p.name.endswith('_vectors.npz')", "('Oracle_Generations.csv','Oracle_Parity.json','Manifest.json')")
assert 'cot=g.cot' not in s and 'CAA SOURCE' not in s and 'Oracle {f}' in s
mod=types.ModuleType('src._external_oracle34');mod.__file__=str(p);mod.__package__='src';sys.modules[mod.__name__]=mod
exec(compile(s,str(p),'exec'),mod.__dict__)
mod.run(root)
