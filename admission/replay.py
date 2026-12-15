"""Exploratory paired replay on observed decision states. No counterfactual learning estimates."""
from pathlib import Path
from types import SimpleNamespace
import csv,json,gzip,hashlib
import numpy as np
from control import Controller,Config
from network import Network
from matching import assign
from models import Layout,make_model
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_bytes())
def replay(case):
    rid=case['run_id'];cfg=Config(**case['config']);folder=ROOT/'results'/rid
    assert (folder/'DONE').read_text()==rid
    rows=[json.loads(s) for s in (folder/'rounds.jsonl').read_bytes().splitlines()]
    if cfg.dataset!='cifar' or cfg.energy==24:
        assert not any('solver_s' in r['admission_diagnostics'] for r in rows)
        return []
    d=ROOT/'data/prepared';split=read(d/f'cifar_split_{cfg.seed}.json')
    y=np.load(d/'cifar_y.npy');hist=np.stack([np.bincount(y[a],minlength=10) for a in split['clients']])
    learn=SimpleNamespace(n=hist.sum(1),hist=hist,classes=10,layout=Layout(make_model('cifar')))
    ctrl=Controller(cfg,learn);net=Network(cfg,rid)
    events=[[] for i in range(120)]
    with gzip.open(folder/'events.jsonl.gz') as f:
        for line in f:
            event=json.loads(line);events[event['round']].append(event)
    record=[]
    for t,row in enumerate(rows):
        tr=net.trace(t);ids=np.flatnonzero(tr['available']);diag=row['admission_diagnostics']
        assert len(events[t])==row['selected']
        if 'solver_s' in diag:
            ep=np.random.default_rng(np.random.SeedSequence([cfg.seed,t,33417])).integers(1,4,600)
            rates=tr['rates'][ids];drop=ctrl.drop_hat[ids];size=ctrl.lengths[0]
            queue=(cfg.capacity+1)/360+net.verify_cost(size-28)
            a=np.clip(np.floor((cfg.deadline-queue+.012)/(size/rates+.012)),0,3).astype(int)
            energy=cfg.training_energy(learn.n[ids],ep[ids])[:,None]+tr['power'][ids,None]*size/rates*(1+drop+drop*drop)
            cost=np.where(1-drop**a>=.9,energy,np.inf)
            answers={rule:assign(cost,30,cfg.capacity,rule,cfg.seed,t) for rule in ('exact','greedy','random')}
            selected=answers[cfg.fallback]
            assert (selected is not None and selected[2]<=cfg.energy)==bool(row['energy_completion']),(rid,t)
            if selected is not None:
                assert abs(selected[2]-diag['candidate_onebit_energy'])<1.e-8,(rid,t)
                if row['energy_completion']:
                    assert set(zip(ids[selected[0]],selected[1]))=={(e['client'],e['endpoint']) for e in events[t]},(rid,t)
            rank=np.argsort(cost.min(1),kind='stable')[:30]
            peak=np.bincount(cost[rank].argmin(1),minlength=12).max()
            x=answers['exact'];g=answers['greedy'];b=answers['random']
            def ok(z):return int(z is not None and z[2]<=cfg.energy)
            assert ok(x)>=max(ok(g),ok(b))
            record.append(dict(run_id=rid,seed=cfg.seed,arm=case['arm'],energy=cfg.energy,source=cfg.fallback,window=t,
              exact=ok(x),greedy=ok(g),random=ok(b),minima_peak=peak,capacity=cfg.capacity,
              gap_J=g[2]-x[2] if x and g else None,
              same_clients=int(np.array_equal(x[0],g[0])) if x and g else None,
              same_assignment=int(np.array_equal(x[0],g[0]) and np.array_equal(x[1],g[1])) if x and g else None))
        for e in events[t]:
            i=e['client'];j=e['endpoint']
            assert abs(e['rate_bytes_s']-tr['rates'][i,j])<1.e-5
            for a in e['attempts']:
                if a['complete_tx']:ctrl.drop_hat[i,j]=.9*ctrl.drop_hat[i,j]+.1*float(a['link_drop'])
    return record

def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--trial',action='store_true')
    opt=p.parse_args()
    plan=read(ROOT/'manifest.json')['cases']
    if opt.trial:
        plan=[c for c in plan if (ROOT/'results'/c['run_id']/'DONE').exists()][:9]
    with ProcessPoolExecutor(max_workers=4) as pool:
        records=[row for group in pool.map(replay,plan) for row in group]
    print('DECISIONS_REPLAYED',len(records),len(plan),flush=True)
    if not opt.trial:
        assert len(plan)==100
        (ROOT/'analysis').mkdir(exist_ok=True)
        with (ROOT/'analysis/replay.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
if __name__=='__main__':main()
