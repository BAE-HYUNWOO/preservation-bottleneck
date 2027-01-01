"""Canonical final dataset and frozen LODO access; no data mutation."""
import pandas as pd
from .paths import DATASET, SPLIT_MANIFEST, HIDDEN_REGISTRY, RESULTS, resolve_project_path

BENCHMARKS = ('musique','nq','repliqa','squad2')
MODELS = ('llama','qwen')
ROLE_COUNTS = {'Train':1200,'Validation':600,'Calibration':600,'IID_Test':300,'OOD_Test':400,'Unused':500}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def load_dataset():
    d = pd.read_parquet(DATASET)
    require(len(d)==3600 and d.id.is_unique and d.id.notna().all(), 'Dataset IDs')
    require(d.groupby(['benchmark','answerable']).size().to_dict()=={(b,a):450 for b in BENCHMARKS for a in (False,True)}, 'Dataset balance')
    return d

def load_manifest(dataset=None):
    d = load_dataset() if dataset is None else dataset
    m = pd.read_csv(SPLIT_MANIFEST)
    require(len(m)==14400 and not m.duplicated(['heldout','id']).any(), 'Manifest keys')
    require(set(m.heldout)==set(BENCHMARKS), 'Manifest folds')
    for f,g in m.groupby('heldout'):
        require(set(g.id)==set(d.id), f'{f}: IDs')
        require(g.role.value_counts().to_dict()==ROLE_COUNTS, f'{f}: roles')
        require((g.loc[g.role=='OOD_Test','benchmark']==f).all(), f'{f}: OOD')
        require((g.loc[g.role.isin(['Train','Validation','Calibration','IID_Test']),'benchmark']!=f).all(), f'{f}: source')
    j=m.merge(d[['id','benchmark','answerable','group_id','context_id']],on='id',suffixes=('_m','_d'),validate='many_to_one')
    for c in ('benchmark','answerable','group_id','context_id'):
        require((j[c+'_m']==j[c+'_d']).all(), f'Manifest mismatch: {c}')
    return m

def load_fold(heldout, role=None):
    require(heldout in BENCHMARKS,'Unknown fold')
    require(role is None or role in ROLE_COUNTS,'Unknown role')
    d=load_dataset(); m=load_manifest(d)
    m=m[m.heldout==heldout]
    if role is not None: m=m[m.role==role]
    return m[['id','heldout','role','base_role','component','question_hash']].merge(d.drop(columns=['split','cv_fold']),on='id',validate='one_to_one')

def _check_model_keys(t,d):
    require(len(t)==7200 and not t.duplicated(['model','id']).any(),'Model/item keys')
    require(set(t.model)==set(MODELS),'Model names')
    for model,g in t.groupby('model'):
        require(set(g.id)==set(d.id),f'{model}: IDs')

def load_hidden_registry(dataset=None):
    d=load_dataset() if dataset is None else dataset
    r=pd.read_csv(HIDDEN_REGISTRY)
    _check_model_keys(r,d)
    r['path']=r.path.map(lambda p:str(resolve_project_path(p)))
    require((r.row>=0).all() and not r.duplicated(['path','row']).any(),'Hidden row keys')
    for p in r.path.unique(): require(resolve_project_path(p).is_file(),f'Missing H5: {p}')
    return r

def load_judgments(dataset=None):
    d=load_dataset() if dataset is None else dataset
    j=pd.read_parquet(RESULTS.parent/'data'/'banks'/'baseline.parquet')
    _check_model_keys(j,d)
    require(j.outcome.isin(['CorrectA','AbsU','WrongA','AbsA','AnsU','InvalidA','InvalidU']).all(),'Outcome labels')
    require((j.correct==j.outcome.isin(['CorrectA','AbsU'])).all(),'Correctness labels')
    k=j.merge(d[['id','answerable','benchmark']],on='id',suffixes=('_j','_d'),validate='many_to_one')
    for c in ('answerable','benchmark'): require((k[c+'_j']==k[c+'_d']).all(),f'Judgment mismatch: {c}')
    return j
