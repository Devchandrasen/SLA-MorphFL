"""Recompute admission, access, workload and paired uncertainty from recorded outcomes.
All intervals are pointwise. The resampling unit is the paired training seed.
"""
from pathlib import Path
import csv, hashlib, json, itertools
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, rows):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def col(rows,k):return np.array([x[k] for x in rows],float)
def metrics(c,folder):
    cfg=c['config'];rid=c['run_id'];d=folder/'results'/rid
    y=read(d/'result.json');p=read(d/'provenance.json')
    rounds=[json.loads(line) for line in (d/'rounds.jsonl').read_bytes().splitlines()]
    assert cfg==y['config']==p['config'] and len(rounds)==120 and y['run_id']==rid
    assert y['evaluation_subset']=='test' and not cfg['validation_only']
    assert [r['round'] for r in rounds]==list(range(120))
    C=np.asarray(y['final_confusion'],float)
    assert (C.sum(1)>0).all()
    f1=2*np.diag(C)/(C.sum(0)+C.sum(1))
    assert abs(f1.mean()-y['final_macro_f1'])<1.e-12
    ns=np.array(y['selections'])
    assert len(ns)==600 and sum(r['selected'] for r in rounds)==ns.sum()
    jain=ns.sum()**2/(600*ns.dot(ns)) if ns.sum() else None
    if jain is not None:assert abs(jain-y['selection_jain'])<1.e-11
    for r in rounds:
        assert (r['selected']>=30 and r['delivery']>=.9 and r['energy']<=cfg['energy'] and r['bytes']<=cfg['budget'])==r['joint']
    assert abs(col(rounds,'joint').mean()-y['joint_compliance'])<1.e-11
    for key,rec in [('energy','energy_total'),('bytes','bytes_total'),('training_examples','processed_training_examples')]:
        assert abs(col(rounds,key).sum()-y[rec])<1.e-6
    calc=[r['admission_diagnostics'] for r in rounds]
    times=[x['solver_s'] for x in calc if 'solver_s' in x]
    done=[r for r in rounds if r['energy_completion']]
    return dict(f1=100*f1.mean(),worst=100*f1.min(),accuracy=100*np.trace(C)/C.sum(),
        joint=100*y['joint_compliance'],empty=100*(col(rounds,'selected')==0).mean(),
        completion=len(done)*100/120,onebit_j=np.mean(col(done,'completion_onebit_energy')) if done else None,
        rejected=sum(x.get('completion_status')=='energy_infeasible' for x in calc),
        examples_k=y['processed_training_examples']/1.e3,MB=y['bytes_total']/1.e6,
        joules=y['energy_total']/120,selected=ns.sum()/120,never=int((ns==0).sum()),jain=jain,
        p10=100*y['fairness']['p10'],controller_ms=1.e3*col(rounds,'control_s').mean(),
        controller_p95_ms=1.e3*np.percentile(col(rounds,'control_s'),95),
        training_ms=1.e3*col(rounds,'local_training_s').mean(),
        solver_calls=len(times) if folder==ROOT else None,solver_ms=1.e3*np.mean(times) if times else None,
        elapsed_s=y['elapsed_s'])
def main():
    assert __debug__
    dest=ROOT/'summaries';cases=read(ROOT/'manifest.json')['cases']
    prev=ROOT.parent/'completion'
    lookup={c['run_id']:c for c in read(prev/'v9_final_manifest.json')['cases']}
    audit=read(ROOT/'analysis/LEDGER_CHECK.json');fresh=read(ROOT/'analysis/FRESH_CHECKPOINT_CHECK.json')
    assert audit['status']==fresh['status']=='passed' and len(audit['ledger'])==len(cases)==100
    assert {c['run_id'] for c in cases if c['config']['seed'] in (60,69)}=={x['run_id'] for x in fresh['checks']}
    for x in fresh['checks']:
        assert x['confusion_matches'] and x['loss_difference']<=1.e-5
        assert x['checkpoint_sha256']==audit['files']['results/'+x['run_id']+'/checkpoint_120.pt']
    for f,h in audit['files'].items():
        if not f.endswith(('.pt','.gz')):assert sha(ROOT/f)==h
    for file in ('LOCK.json','scheduler_lock.json'):
        for name,h in read(ROOT/file).items():assert sha(ROOT/name)==h,(name,h)
    data={};metrics_list=[]
    for c in cases:
        cfg=c['config'];old=lookup[c['parent']];arm=c['arm'];s=cfg['seed']
        assert all(cfg[k]==v for k,v in old['config'].items())
        assert read(ROOT/'results'/c['run_id']/'provenance.json')['initial_model_sha256']==read(prev/'results'/c['parent']/'provenance.json')['initial_model_sha256']
        name=cfg['dataset']+'_split_'+str(s)+'.json'
        assert sha(ROOT/'data/prepared'/name)==sha(prev/'data/prepared'/name)
        condition=arm+'_'+cfg['dataset']+'_'+str(int(cfg['energy']))
        pairs=[(str(cfg['age_bonus']) if arm=='age' else cfg['fallback'],c,ROOT)]
        if arm!='congested':pairs.append(('0.05' if arm=='age' else 'exact',old,prev))
        for rule,case,folder in pairs:
            key=(condition,rule,s)
            if key in data:continue
            vals=metrics(case,folder);metrics_list=list(vals)
            data[key]=dict(condition=condition,rule=rule,seed=s,run_id=case['run_id'],**vals)
    assert len(data)==150
    write(dest/'seeds.csv',[data[k] for k in sorted(data)])
    draws=np.random.default_rng(20261215).integers(10,size=(20000,10))
    means=[];diff=[]
    for cond in sorted(set(k[0] for k in data)):
        order=['0.05','0.5'] if cond.startswith('age') else ['exact','greedy','random']
        groups={rule:[data[cond,rule,s] for s in range(60,70)] for rule in order}
        for k in metrics_list:
            x={rule:col(rows,k) for rule,rows in groups.items()}
            for rule,a in x.items():
                t=a[np.isfinite(a)]
                if t.size:means.append(dict(condition=cond,rule=rule,measure=k,n=t.size,mean=t.mean(),sd=t.std(ddof=1) if t.size>1 else None))
            for a,b in ([('0.5','0.05')] if len(order)==2 else itertools.combinations(order,2)):
                delta=x[a]-x[b]
                if not np.isfinite(delta).all():continue
                lo,hi=np.percentile(delta[draws].mean(1),[2.5,97.5])
                diff.append(dict(condition=cond,first=a,second=b,measure=k,n=10,mean=delta.mean(),low=lo,high=hi))
    write(dest/'means.csv',means);write(dest/'paired.csv',diff)
    print('Verified 100 new cases, 50 distinct parent runs and 20 fresh checkpoint evaluations.')
if __name__=='__main__':main()
