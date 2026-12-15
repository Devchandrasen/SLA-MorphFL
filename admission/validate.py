import json, hashlib, os, itertools, sys
from pathlib import Path
import numpy as np
from matching import assign
from study import run_id, code_hash
from control import Config
base=Path(__file__).resolve().parent
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads((base/path).read_bytes())

def validate():
    for name,h in read('LOCK.json').items():assert digest(base/name)==h,name
    d=base/'data/prepared'
    src=read('data/prepared/data_audit.json')['prepared_sha256']
    for ds in ['cifar','wisdm','ucihar']:
        for xy in ['x','y']:
            name=ds+'_'+xy+'.npy'
            assert digest(d/name)==src[name],name
    splits=read('data/prepared/v9_data_audit.json')['split_sha256']
    for name in d.glob('*split*json'):assert digest(name)==splits[name.name]
    m=read('manifest.json')
    assert len(m['cases'])==100 and code_hash()==m['code_sha256']
    for c in m['cases']:assert run_id(Config(**c['config']))==c['run_id']
    rng=np.random.default_rng(1225)
    for rep in range(60):
        cost=rng.uniform(.001,1,(5,3));cost[rng.random(cost.shape)<.45]=np.inf
        lim=rep%2+1
        truth=min(sum(cost[i,j] for i,j in zip(indices,ends)) for indices in itertools.combinations(range(5),3)
                  for ends in itertools.product(range(3),repeat=3) if max(ends.count(k) for k in range(3))<=lim)
        for rule in ('greedy','random','exact'):
            cand=assign(cost,3,lim,rule,rep,0)
            if cand is not None:
                rows,js,e=cand
                assert len(set(rows))==3 and np.isfinite(e) and e+1e-12>=truth and np.bincount(js).max()<=lim
            if rule=='exact':assert (cand is None and np.isinf(truth)) or abs(cand[2]-truth)<1e-12
    print('LOCK_INPUTS_100_CASES_60_EXHAUSTIVE_TESTS_OK',code_hash(),flush=True)
if __name__=='__main__':validate()
