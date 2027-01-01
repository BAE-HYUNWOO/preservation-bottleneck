import os, json, hashlib, time, gc, zipfile, shutil, math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from .hidden_state_acquisition import Store, AdaptiveBatch, select_length_batch, logical_flops, trim_generated
from .provail_common import user_content, list_value, digest

ROOT=Path('/root/autodl-tmp/preservation-bottleneck')
MODEL=Path('/root/rlads_models/Qwen3-8B')
SUFFIX=[151645,198,151644,77091,198,151667,271,151668,271]
SHAPE=(800,36,12,4096)

def run():
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    p=ROOT/'data/external/Dataset.parquet'; out=ROOT/'data/activations/qwen8_external'; out.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(p.read_bytes()).hexdigest(); assert sha=='a062175dd433a968822d2b6eb2b80bb72c6c825d94785f4bda2d251d1000d5c0'
    df=pd.read_parquet(p).sort_values('id'); assert len(df)==800 and df.id.is_unique
    ids=pd.read_parquet(ROOT/'data/external/external.parquet').sort_values('id').reset_index(drop=True)
    assert df[['id','benchmark','answerable']].reset_index(drop=True).equals(ids[['id','benchmark','answerable']]), 'Manifest ID/label mismatch'
    assert df.groupby(['benchmark','answerable']).size().to_dict()=={('newsqa',False):200,('newsqa',True):200,('qasper',False):200,('qasper',True):200}
    assert df[['context','question','gold_answers']].notna().all().all()
    assert df.context.str.strip().ne('').all() and df.question.str.strip().ne('').all()
    df['original_gold_answers']=df.gold_answers.map(list_value)
    assert df.loc[df.answerable,'original_gold_answers'].map(lambda a: bool(a) and all(isinstance(x,str) for x in a)).all()
    df['gold_answer']=[a[0] if y else 'ABSTAIN' for a,y in zip(df.original_gold_answers,df.answerable)]
    rows=df.to_dict('records')
    for r in rows:
        r['id']=str(r['id']); r['answerable']=bool(r['answerable']); r['original_gold_answers']=list_value(r['original_gold_answers'])
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True); tok.padding_side='left'
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    # Cache is bound to exact dataset, rendered user content and tokenizer files.
    contents=[user_content(r) for r in rows]
    tokenizer_files=[(f.name,hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(MODEL.iterdir()) if f.is_file() and (f.name.startswith('tokenizer') or f.name in ('vocab.json','merges.txt','chat_template.jinja','config.json'))]
    cache_key=digest(['qwen8-token-cache-v1',sha,contents,tokenizer_files,transformers.__version__,SUFFIX])
    cache=out/'tokenized_inputs.json'
    prepared=[]
    if cache.exists():
        saved=json.loads(cache.read_text())
        if saved.get('key')==cache_key:
            prepared=saved['prepared']
            assert len(prepared)<=len(rows)
            for item in prepared:
                assert item['prompt_ids'][-9:]==SUFFIX and item['positions']==list(range(len(item['prompt_ids'])-12,len(item['prompt_ids'])))
            print(f'[TOKEN CACHE] {len(prepared)}/800 reused',flush=True)
    kw=dict(add_generation_prompt=True,enable_thinking=False)
    start_time=time.monotonic(); initial_tokens=len(prepared)
    for offset in range(initial_tokens,len(rows),64):
        chunk=rows[offset:offset+64]
        texts=contents[offset:offset+64]
        rendered=[tok.apply_chat_template([{'role':'user','content':text}],tokenize=False,**kw) for text in texts]
        enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True,padding=False,truncation=False)
        gold_batch=tok([r['gold_answer'] for r in chunk],add_special_tokens=False,padding=False,truncation=False)['input_ids']
        for r,text,render,ids,offsets,gold in zip(chunk,texts,rendered,enc['input_ids'],enc['offset_mapping'],gold_batch):
            ids=list(ids); start=render.rfind(text); assert start>=0
            end=start+len(text); qs=end-len(r['question'].strip())
            qp=[j for j,(a,b) in enumerate(offsets) if a<end and b>qs and b>a]
            assert len(qp)>=3 and offsets[qp[-1]][1]==end and ids[-9:]==SUFFIX
            pos=qp[-3:]+list(range(qp[-1]+1,len(ids))); assert pos==list(range(len(ids)-12,len(ids)))
            prepared.append(dict(prompt_ids=ids,positions=pos,position_tokens=tok.convert_ids_to_tokens([ids[j] for j in pos]),gold_ids=gold,gold_tokens=tok.convert_ids_to_tokens(gold)))
        tmp=cache.with_suffix('.tmp'); tmp.write_text(json.dumps({'key':cache_key,'prepared':prepared},ensure_ascii=False)); tmp.replace(cache)
        done=len(prepared); rate=(done-initial_tokens)/max(time.monotonic()-start_time,1e-6)
        print(f'[TOKEN] {done}/800 ({done/8:.1f}%) | {rate:.2f}/s | ETA {(800-done)/rate/60:.1f} min',flush=True)
    assert len(prepared)==800
    signature=digest(['qwen8-external-acquire-v1',sha,prepared,[(f.name,f.stat().st_size,f.stat().st_mtime_ns) for f in sorted(MODEL.glob('*')) if f.is_file()],str(torch.__version__),transformers.__version__])
    if not (out/'hidden_states.h5').exists(): assert shutil.disk_usage(out).free>math.prod(SHAPE)*2+2**30
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',use_kernels=False).eval()
    assert (len(model.model.layers),model.config.hidden_size)==(36,4096)
    assert max(len(x['prompt_ids']) for x in prepared)+64<=model.config.max_position_embeddings
    eos=model.generation_config.eos_token_id or tok.eos_token_id; eos_set=set(eos if isinstance(eos,list) else [eos]); cfg=GenerationConfig(do_sample=False,max_new_tokens=64,use_cache=True,eos_token_id=eos,pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id)
    def batch(idx):
        items=[prepared[i] for i in idx]; seq=[x['prompt_ids'] for x in items]; x=tok.pad({'input_ids':seq},padding=True,return_tensors='pt').to('cuda'); b,n=x.input_ids.shape
        assert x.attention_mask[:,-12:].all(); hs=np.empty((b,36,12,4096),np.float16); seen=set(); hooks=[]
        def hook(l):
            def fn(m,a,o):
                if l in seen:return
                h=o[0] if isinstance(o,tuple) else o; assert h.shape[:2]==(b,n)
                hs[:,l]=h[:,-12:].detach().to(torch.float16).cpu().numpy(); seen.add(l)
            return fn
        t=time.monotonic()
        try:
            for l,m in enumerate(model.model.layers): hooks.append(m.register_forward_hook(hook(l)))
            with torch.inference_mode(): y=model.generate(**x,generation_config=cfg,logits_to_keep=1)
        finally:
            for h in hooks:h.remove()
        assert len(seen)==36; torch.cuda.synchronize(); elapsed=time.monotonic()-t; rec=[]
        for item,g in zip(items,y[:,n:].cpu().tolist()):
            g=trim_generated(g,eos_set); rec.append(dict(**item,prompt_length=len(item['prompt_ids']),generation_ids=g,response=tok.decode(g,skip_special_tokens=True,clean_up_tokenization_spaces=False),generation_length=len(g),terminated_eos=bool(g and g[-1] in eos_set),generation_flops=logical_flops(model.config,len(item['prompt_ids']),len(g)),batch_seconds=elapsed,batch_size=b,amortized_seconds=elapsed/b))
        return hs,rec
    store=Store(out/'hidden_states.h5',rows,SHAPE,signature); ctl=AdaptiveBatch(initial=4,maximum=512,stable_batches=4); start=time.monotonic(); initial=int(store.done().sum()); events=[]
    try:
        pending=sorted(np.flatnonzero(~store.done()).tolist(),key=lambda i:len(prepared[i]['prompt_ids']))
        while pending:
            idx=select_length_batch(pending,prepared,ctl.cap); n=len(idx); torch.cuda.reset_peak_memory_stats(); oom=False
            try: hs,rec=batch(idx)
            except torch.OutOfMemoryError: oom=True
            if oom:
                gc.collect(); torch.cuda.empty_cache(); old=ctl.cap; ctl.oom(n); print(f'OOM {n} -> {ctl.cap}',flush=True); events.append({'oom':n,'next':ctl.cap}); continue
            store.commit(idx,hs,rec); del hs,rec; del pending[:n]; old=ctl.cap; ctl.success(n); done=800-len(pending); rate=(done-initial)/max(time.monotonic()-start,1e-6); peak=torch.cuda.max_memory_allocated()/2**30
            events.append({'done':done,'batch':n,'next':ctl.cap,'peak_gib':peak}); print(f'{done}/800 ({done/8:.1f}%) | {rate:.2f}/s | ETA {(800-done)/rate/60:.1f} min | batch={n} next={ctl.cap} peak={peak:.2f} GiB',flush=True)
        store.validate(range(800),prepared)
        records=[dict(**{k:r[k] for k in ('id','benchmark','answerable','gold_answer','original_gold_answers')},**json.loads(store.f['records'].asstr()[i])) for i,r in enumerate(rows)]
        for i,r in enumerate(records): r['row_index']=i
        tmp=out/'baseline.jsonl.tmp'; tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records)); tmp.replace(out/'baseline.jsonl')
        review=pd.DataFrame([{k:v for k,v in r.items() if k!='prompt_ids'} for r in records]); review.to_csv(out/'baseline_review.csv',index=False)
        report=dict(status='PASS',shape=SHAPE,dataset_sha256=sha,signature=signature,completed=800,suffix_ids=SUFFIX,events=events,elapsed_seconds=time.monotonic()-start,output=str(out),hidden_bytes=(out/'hidden_states.h5').stat().st_size)
        (out/'complete.json').write_text(json.dumps(report,indent=2))
        with zipfile.ZipFile(ROOT.parent/'Qwen3_8B_21_Baseline_Audit.zip','w',zipfile.ZIP_DEFLATED) as z:
            z.write(out/'complete.json','Audit.json'); z.write(out/'baseline_review.csv','baseline_review.csv')
        print('COMPLETE',out,flush=True)
    finally: store.close()
