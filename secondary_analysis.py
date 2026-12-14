"""Exploratory paired effects and participation summaries from frozen records."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(name):return json.loads((ROOT/name).read_text())
def cohort(rows):
    methods={'coverage','nocoverage','fedcbs_acg_qr','fedacg_qr'}
    return [r for r in rows if r['config']['attack']==0 and
        (('primary' in r['groups'] and r['config']['method'] in methods) or
         ('system_ablation' in r['groups'] and r['config']['method'] in {'random','fixed1'}))]
def select(rows,ds,method):
    z=sorted([r for r in cohort(rows) if r['config']['dataset']==ds and r['config']['method']==method],key=lambda r:r['config']['seed'])
    assert [r['config']['seed'] for r in z]==list(range(40,50)),(ds,method)
    return z
def summary(values):
    v=np.asarray(values,dtype=float);return dict(mean=float(v.mean()),sd=float(v.std(ddof=1)))
def csvout(name,rows):
    with (ROOT/'analysis'/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def run():
    plan=read('SECONDARY_ANALYSIS_PLAN.json');assert sha(ROOT/'analysis/records.json')==plan['records_sha256']
    records=read('analysis/records.json');history=read('analysis/secondary_participation_history.json')
    assert history['status']=='passed';byid={r['run_id']:r for r in cohort(records)}
    assert set(byid)=={r['run_id'] for r in history['runs']}
    participation=[]
    for r in history['runs']:
        counts=np.asarray(byid[r['run_id']]['result']['selections'],dtype=int)
        assert r['selection_counts']==counts.tolist()
        gaps=np.asarray(r['longest_gaps'],dtype=int);assert gaps.shape==(600,) and ((gaps>=0)&(gaps<=120)).all()
        assert (gaps[counts==0]==120).all()
        value=dict(run_id=r['run_id'],dataset=r['dataset'],method=r['method'],seed=r['seed'],
            never_selected=int((counts==0).sum()),active_clients=int((counts>0).sum()),
            median_count=float(np.median(counts)),p90_count=float(np.quantile(counts,.9)),maximum_count=int(counts.max()),
            selection_jain=float(counts.sum()**2/(600*np.square(counts).sum())),
            mean_longest_gap=float(gaps.mean()),p90_longest_gap=float(np.quantile(gaps,.9)))
        assert abs(value['selection_jain']-byid[r['run_id']]['metrics']['selection_jain'])<1e-12
        participation.append(value)
    effects=[];differences=[]
    for ds in plan['datasets']:
        proposed=select(records,ds,'coverage')
        for control in plan['controls']:
            other=select(records,ds,control)
            metrics=dict(plan['paired_metrics'])
            if ds=='wisdm':metrics.update({f'class_f1_{c}':100 for c in range(6)})
            for metric,scale in metrics.items():
                p=np.asarray([r['metrics'][metric] for r in proposed])*scale
                c=np.asarray([r['metrics'][metric] for r in other])*scale;delta=p-c
                key=f'{ds}/{control}/{metric}';seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
                rng=np.random.default_rng(seed);sample=delta[rng.integers(0,10,(20000,10))].mean(1)
                lo,hi=np.quantile(sample,[.025,.975])
                effects.append(dict(dataset=ds,control=control,metric=metric,n=10,proposed_mean=float(p.mean()),proposed_sd=float(p.std(ddof=1)),
                    control_mean=float(c.mean()),control_sd=float(c.std(ddof=1)),effect=float(delta.mean()),ci_low=float(lo),ci_high=float(hi)))
                for s,a,b,d in zip(plan['seeds'],p,c,delta):differences.append(dict(dataset=ds,control=control,metric=metric,seed=s,proposed=float(a),control_value=float(b),difference=float(d)))
    groups=[]
    for ds,method in sorted({(r['dataset'],r['method']) for r in participation}):
        z=[r for r in participation if r['dataset']==ds and r['method']==method]
        assert len(z)==10
        g=dict(dataset=ds,method=method,n=10)
        for metric in ['never_selected','active_clients','median_count','p90_count','maximum_count','selection_jain','mean_longest_gap','p90_longest_gap']:
            v=summary([r[metric] for r in z]);g[metric+'_mean']=v['mean'];g[metric+'_sd']=v['sd']
        groups.append(g)
    controller=[]
    for ds in ['cifar','wisdm','ucihar']:
        z=select(records,ds,'coverage');qrecords=[]
        for r in z:
            windows=[json.loads(line) for line in (ROOT/'results'/r['run_id']/'rounds.jsonl').read_text().splitlines()]
            assert len(windows)==120
            q=np.asarray([w['queues'] for w in windows]);assert q.shape==(120,3)
            qrecords.append(dict(run_id=r['run_id'],seed=r['config']['seed'],
                delivery_queue_active=float((q[:,0]>0).mean()),byte_queue_active=float((q[:,1]>0).mean()),energy_queue_active=float((q[:,2]>0).mean()),
                delivery_queue_max=float(q[:,0].max()),byte_queue_max=float(q[:,1].max()),energy_queue_max=float(q[:,2].max()),
                control_ms=r['metrics']['control_s_mean']*1000,recovery_windows=r['metrics']['recovery_windows']))
        controller.append(dict(dataset=ds,runs=qrecords))
    recovery=dict(total_windows=sum(r['config']['rounds'] for r in records),
        recovery_windows=sum(int(r['metrics']['recovery_windows']) for r in records),
        cases_using_recovery=sum(r['metrics']['recovery_windows']>0 for r in records))
    audit=read('analysis/analysis_manifest.json');recovery_outcomes=[]
    for ds in ['cifar','wisdm','ucihar']:
        selected=[];cases=0
        for r in records:
            if r['config']['dataset']!=ds or not r['metrics']['recovery_windows']:continue
            name='results/'+r['run_id']+'/rounds.jsonl';assert sha(ROOT/name)==audit['per_run_sha256'][name]
            windows=[json.loads(v) for v in (ROOT/name).read_text().splitlines()]
            active=[v for v in windows if v['admission_recovery']]
            assert len(active)==r['metrics']['recovery_windows'];selected.extend(active);cases+=1
        recovery_outcomes.append(dict(dataset=ds,cases=cases,windows=len(selected),
            joint_successes=sum(bool(v['joint']) for v in selected),
            byte_violations=sum(bool(v['byte_violation']) for v in selected),
            energy_violations=sum(bool(v['energy_violation']) for v in selected),
            mean_delivery=float(np.mean([v['delivery'] for v in selected])) if selected else None))
    assert sum(v['windows'] for v in recovery_outcomes)==recovery['recovery_windows']
    csvout('secondary_effects.csv',effects);csvout('secondary_paired_differences.csv',differences)
    csvout('secondary_participation.csv',participation);csvout('secondary_participation_summary.csv',groups)
    output=dict(status='passed',plan_sha256=sha(ROOT/'SECONDARY_ANALYSIS_PLAN.json'),records_sha256=sha(ROOT/'analysis/records.json'),
        history_sha256=sha(ROOT/'analysis/secondary_participation_history.json'),effects=effects,participation=groups,
        controller=controller,recovery=recovery,recovery_outcomes=recovery_outcomes,
        intervals='Exploratory pointwise descriptive paired training seed bootstrap intervals. No new confirmatory tests or independent test subjects.',
        new_training=False)
    (ROOT/'analysis/secondary_analysis.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print('EXPLORATORY_ANALYSIS_COMPLETE',len(effects),'effects',len(participation),'run histories',recovery,flush=True)
    return output
if __name__=='__main__':run()
