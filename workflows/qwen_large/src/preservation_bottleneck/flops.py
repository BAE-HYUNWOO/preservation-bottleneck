import json
import pandas as pd
from pathlib import Path
from .paths import ROOT

def run(root=ROOT,output=None):
    R=Path(root); O=Path(output or R/'results/analysis157e'); O.mkdir(parents=True,exist_ok=True)
    REF=R/'configs/analysis_reference'
    def csv(n): return pd.read_csv(R/'results'/n)
    rows=[]
    for m,name,stage,det in [('llama','Llama-3.2-3B-Instruct','full116_pilot_v1','detector100_v1'),('qwen','Qwen3-4B','full142_qwen_v1','detector_qwen123_v1')]:
     c=json.loads((R/'configs/model_architectures'/f'{m}.json').read_text());d=c['hidden_size'];L=c['num_hidden_layers'];q=c['num_attention_heads']*c.get('head_dim',d//c['num_attention_heads']);k=c['num_key_value_heads']*c.get('head_dim',d//c['num_attention_heads']);f=c['intermediate_size'];head=2*d*c['vocab_size'];b={}
     lengths=pd.read_parquet(R/'data/banks/token_lengths.parquet')
     lengths=lengths[lengths.model==m]; assert len(lengths)==3600 and lengths.id.is_unique
     b=lengths.set_index('id').to_dict('index')
     x=pd.read_parquet(R/'data/banks'/f'predictions_{m}.parquet')
     s=pd.read_csv(R/'artifacts/frozen'/m/'adaptive/Frozen_Selections.csv').set_index('heldout')
     t=pd.read_csv(R/'artifacts/frozen'/m/'detector/Frozen_Selections.csv').set_index('heldout');assert len(x)==42000
     for r in x.itertuples():
      if r.method=='Oracle':continue
      p=b[r.id]['prompt_length'];g=b[r.id]['generation_length'];n=max(g-1,0);w=2*(2*d*q+2*d*k+3*d*f);block=w*p+2*q*p*(p+1);base=L*(w*(p+n)+4*q*(p*(p+1)/2+n*p+n*(n+1)/2))+head*max(g,1)
      gated=r.method=='Detector+HA' or r.method.endswith(('_A','_U'));ha=gated and r.alert and (r.method=='Detector+HA' or r.method.startswith('HA_U+'));edit=bool(r.intervention and r.strength!=0 and not ha);dl=int(t.loc[r.heldout,'layer']);sl=int(s.loc[r.heldout,'layer']);adaptive='Adaptive' in r.method
      # Relative to previous single-prefill estimate: remove fictitious LM head for HA.
      # Partial replay starts at block after edited hidden output; same-layer adaptive decision can be fused.
      single=-head if ha else 0
      partial=single+(-(L-dl-1)*block if ha else (max(0,dl-sl)*block if gated and edit else 0))
      # Conservative full feature prefill, replay full prefill on positive action; no replay for fixed ungated.
      two=single+(L*block if edit and (gated or adaptive) else 0)
      rows.append((m,r.heldout,r.role,r.method,base,single,partial,two,int(edit),int(ha)))
    y=pd.DataFrame(rows,columns=['model','heldout','role','method','direct','single_delta','partial_delta','two_delta','edits','ha']);f=y.groupby(['model','heldout','role','method']).sum();cols=['single_delta','partial_delta','two_delta'];f[cols]=f[cols].div(f.direct,axis=0);f.reset_index().to_csv(O/'Fold_Corrections.csv',index=False);v=f.groupby(['model','role','method'])[cols].mean().reset_index();old=pd.concat([pd.read_csv(REF/'ProVAIL_136_MainTable_FLOPs.csv').query("model == 'llama'"),pd.read_csv(REF/'ProVAIL_144_Qwen_FLOPs.csv')]);v=v.merge(old,on=['model','role','method'],validate='one_to_one');
    for col in cols:v[col.replace('_delta','_rFLOPs')]=v.rFLOPs+v[col]
    v.to_csv(O/'Recomputed_FLOPs.csv',index=False);print(v[v.method.isin(['Detector+HA','Adaptive','AdaptivePenalty_U','HA_U+AdaptivePenalty_A','Fixed'])].to_string(index=False))
