"""External OOD baseline only; reuse audited legacy generation and storage."""
import gc, json, re, hashlib, shutil, zipfile
from pathlib import Path
from collections import Counter
from . import hidden_state_acquisition as A
from . import provail_common as C

def prepare(tok,r,key,suffix,maxpos):
    messages=[{'role':'user','content':C.user_content(r)}]
    kw={'enable_thinking':False} if key=='qwen' else {}
    rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**kw)
    content=messages[0]['content']; start=rendered.rfind(content); assert start>=0
    end=start+len(content); begin=end-len(r['question'].strip())
    enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True); ids=list(enc['input_ids'])
    assert ids==list(tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,**kw))
    q=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<end and b>begin and b>a]
    assert len(q)>=3 and q[-3:]==list(range(q[-1]-2,q[-1]+1)) and enc['offset_mapping'][q[-1]][1]==end,r['id']
    tail=list(range(q[-1]+1,len(ids))); assert len(tail)==suffix,r['id']
    pos=q[-3:]+tail; assert len(ids)+C.MAX_NEW<=maxpos,r['id']
    gold=list(tok(r['gold_answer'],add_special_tokens=False)['input_ids'])
    return dict(prompt_ids=ids,positions=pos,position_tokens=tok.convert_ids_to_tokens([ids[i] for i in pos]),gold_ids=gold,gold_tokens=tok.convert_ids_to_tokens(gold))

def run(root=C.ROOT):
    import torch, transformers, h5py, pandas as pd, numpy as np
    from transformers import AutoTokenizer, AutoModelForCausalLM
    root=Path(root); path=root/'data/extensions/final_candidate09/Candidate_Dataset.parquet'; outroot=root/'results/extensions/baseline13'; outroot.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    d=pd.read_parquet(path).sort_values('id'); assert len(d)==1544 and d.id.is_unique
    assert Counter(zip(d.benchmark,d.answerable))==Counter({('qasper',True):372,('qasper',False):372,('newsqa',True):400,('newsqa',False):400})
    old=pd.read_parquet(root/'data/splits98/Dataset.parquet').set_index('id'); assert len(old)==3600 and set(d.id).isdisjoint(old.index)
    rows=[]
    for r in d.to_dict('records'):
        refs=C.list_value(r['gold_answers']); assert bool(refs)==bool(r['answerable']) or not r['answerable']
        rows.append(dict(r,original_gold_answers=refs,gold_answer=refs[0] if r['answerable'] else 'ABSTAIN',context_id=r['context_hash'],cv_fold=-1,split='External OOD Test'))
    pilot=[]
    for b in ('qasper','newsqa'):
        for a in (True,False):
            ix=[i for i,r in enumerate(rows) if r['benchmark']==b and r['answerable']==a]; pilot+=sorted(ix,key=lambda i:C.digest([42,rows[i]['id']]))[:5]
    registry=[]
    for key in ('llama','qwen'):
        name,l,h,suffix=C.MODELS[key]; out=outroot/key; out.mkdir(exist_ok=True)
        mp=Path('/root/rlads_models')/name; tok=AutoTokenizer.from_pretrained(mp,local_files_only=True,use_fast=True); assert tok.is_fast
        if tok.pad_token_id is None: tok.pad_token=tok.eos_token
        with h5py.File(root/f'data/activations/{key}.h5','r') as f:
            ix=[0, len(f['id'])//2,len(f['id'])-1]; originals=[(f['id'].asstr()[i],json.loads(f['records'].asstr()[i])) for i in ix]
        template=tok.chat_template; date=None
        if key=='llama':
            def extract_date(record):
                header=tok.decode(
                    record['prompt_ids'][:64],
                    skip_special_tokens=False
                ).split('<|eot_id|>')[0]
                m=re.search(r'Today Date:\s*([^\n]+)',header)
                assert m, repr(header)
                return m.group(1).strip()

            with h5py.File(root/'data/activations/llama.h5','r') as f:
                date_counts=Counter(
                    extract_date(json.loads(x))
                    for x in f['records'].asstr()
                )

            date=date_counts.most_common(1)[0][0]
            print('Llama original date distribution:',dict(date_counts),flush=True)
            print('Llama extension fixed date:',date,flush=True)

            def set_date(value):
                tok.chat_template='{% set date_string = '+repr(value)+' %}'+template

            set_date(date)
        model=AutoModelForCausalLM.from_pretrained(mp,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda'); model.requires_grad_(False)
        assert (model.config.num_hidden_layers,model.config.hidden_size)==(l,h)
        for rid,x in originals:
            if key=='llama':
                set_date(extract_date(x))
            r=old.loc[rid].to_dict(); r['id']=rid; p=prepare(tok,r,key,suffix,model.config.max_position_embeddings); assert p['prompt_ids']==x['prompt_ids'] and p['positions']==x['positions'],rid
        if key=='llama': set_date(date)
        print(key,'original prompt parity PASS',date,flush=True)
        prepared=[]
        for i,r in enumerate(rows):
            prepared.append(prepare(tok,r,key,suffix,model.config.max_position_embeddings))
            if (i+1)%100==0: print(key,'prompt validation',i+1,'/',len(rows),flush=True)
        shape=(len(rows),l,3+suffix,h); hp=out/'hidden_states.h5'
        if not hp.exists(): assert shutil.disk_usage(out).free>int(np.prod(shape))*2+500_000_000
        sig=C.digest(['extension13-v1',hashlib.sha256(path.read_bytes()).hexdigest(),key,date,prepared,str(torch.__version__),transformers.__version__,[(str(p.relative_to(mp)),p.stat().st_size,p.stat().st_mtime_ns) for p in sorted(mp.rglob('*')) if p.is_file()]])
        store=A.Store(hp,rows,shape,sig)
        try:
            # Compare singleton vs paired inference before acquisition. No gold-dependent generation.
            sample=sorted(pilot,key=lambda i:len(prepared[i]['prompt_ids']))[:2]
            with torch.inference_mode():
                bh,br=A.run_batch(model,tok,[prepared[i] for i in sample],key)
                checks=[]
                for j,i in enumerate(sample):
                    sh,sr=A.run_batch(model,tok,[prepared[i]],key)
                    x=bh[j].astype('float32').reshape(-1); y=sh[0].astype('float32').reshape(-1)
                    checks.append(dict(id=rows[i]['id'],same_tokens=br[j]['generation_ids']==sr[0]['generation_ids'],cosine=float(np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))),max_abs=float(np.max(np.abs(x-y)))))
            (out/'parity.json').write_text(json.dumps(checks,indent=2)); print(key,'batch parity',checks,flush=True)
            assert all(x['same_tokens'] and x['cosine']>0.999 for x in checks),'Batch parity failed; inspect parity.json'
            ctl=A.AdaptiveBatch(initial=4,maximum=512,stable_batches=4)
            A.execute_phase(model,tok,prepared,store,pilot,key,'PILOT',ctl); store.validate(pilot,prepared)
            A.execute_phase(model,tok,prepared,store,list(range(len(rows))),key,'FULL',ctl); store.validate(range(len(rows)),prepared); store.export(rows,out)
            (out/'complete.json').write_text(json.dumps(dict(model=key,shape=shape,completed=len(rows),signature=sig,date=date,prompt_parity=3,max_new_tokens=C.MAX_NEW),indent=2))
        finally:
            store.close(); del model,tok; gc.collect(); torch.cuda.empty_cache()
        registry.extend(dict(model=key,id=r['id'],path=str(hp),row=i) for i,r in enumerate(rows))
    pd.DataFrame(registry).to_csv(outroot/'registry.csv',index=False)
    audit=root.parent/'Benchmark_Extension_13_Baseline_Audit.zip'
    with zipfile.ZipFile(audit,'w',zipfile.ZIP_DEFLATED) as z:
        for p in outroot.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv','.jsonl'): z.write(p,p.relative_to(outroot))
    print('COMPLETE',audit,flush=True)
