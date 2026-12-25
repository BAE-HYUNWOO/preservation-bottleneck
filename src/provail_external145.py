from pathlib import Path
import json, os, zipfile, traceback
from collections import Counter

def run(root=str(__import__("pathlib").Path(__file__).resolve().parents[1])):
    from datasets import load_dataset
    root=Path(root); out=root/'data/external145'; out.mkdir(parents=True,exist_ok=True)
    report={}
    for name, candidates in {'qasper':['allenai/qasper'],'newsqa':['newsqa','lucadiliello/newsqa','google-research-datasets/newsqa']}.items():
        errors=[]; report[name]={'attempts':errors}
        for repo in candidates:
            try:
                print('[DOWNLOAD]',name,repo,flush=True)
                ds=load_dataset(repo,cache_dir=str(out/'hf_cache'))
                dest=out/name; dest.mkdir(exist_ok=True)
                info={}; examples=[]
                for split, rows in ds.items():
                    print('[RAW]',name,split,len(rows),flush=True)
                    rows.to_parquet(str(dest/(split+'.parquet')))
                    info[split]={'rows':len(rows),'features':str(rows.features)}
                    for i in range(min(12,len(rows))):
                        examples.append({'split':split,'row':i,'record':rows[i]})
                (out/(name+'_Examples.json')).write_text(json.dumps(examples,ensure_ascii=False,indent=2,default=str))
                report[name].update(repo=repo,splits=info,status='downloaded_unverified')
                break
            except Exception as e:
                errors.append({'repo':repo,'error':repr(e),'traceback':traceback.format_exc()[-3000:]})
                print('[ERROR]',repo,repr(e),flush=True)
        else: report[name]['status']='failed'
    (out/'Raw_Manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    target=root.parent/'ProVAIL_145_Raw_Audit.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in out.glob('*.json'): z.write(p,p.name)
    print(json.dumps(report,ensure_ascii=False,indent=2)); print('AUDIT:',target)
