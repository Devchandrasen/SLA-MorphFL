"""Generate fixed paired analyses from the complete audited extension."""
from pathlib import Path
import csv,hashlib,itertools,json
import numpy as np
from audit_v9 import audit,dump

ROOT=Path(__file__).resolve().parent
def paired(differences,key,confirmatory=False):
    x=np.asarray(differences,float);assert len(x)==10 and np.isfinite(x).all()
    seed=int(hashlib.sha256(('v9:'+key).encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed);boot=x[rng.integers(0,len(x),(20000,len(x)))].mean(1)
    r=dict(n=10,mean=float(x.mean()),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)),differences=x.tolist())
    if confirmatory:
        signs=np.asarray(list(itertools.product([-1.,1.],repeat=10)))
        r['p_exact']=float(np.mean(np.abs((signs*x).mean(1))>=abs(x.mean())-1e-12))
    return r
def correct(rows):
    order=np.argsort([r['p_exact'] for r in rows],kind='stable');running=0.
    for rank,index in enumerate(order):
        running=max(running,(len(rows)-rank)*rows[index]['p_exact']);rows[index]['p_holm']=min(1.,running)
def choose(records,ds,method,energy=24.,mix=.5,guard=True):
    rows=[r for r in records if r['config']['dataset']==ds and r['config']['method']==method and
          r['config']['energy']==energy and r['config']['coverage_target_mix']==mix and r['config']['energy_completion']==guard]
    rows.sort(key=lambda r:r['config']['seed']);assert [r['config']['seed'] for r in rows]==list(range(60,70)),(ds,method,energy,mix,guard)
    return rows
def means(rows):
    result={}
    for key,value in rows[0]['metrics'].items():
        if isinstance(value,(float,int)):
            a=np.asarray([r['metrics'][key] for r in rows],float)
            result[key]=dict(mean=float(a.mean()),sd=float(a.std(ddof=1)))
        elif isinstance(value,list):
            a=np.asarray([r['metrics'][key] for r in rows],float)
            result[key]=dict(mean=a.mean(0).tolist(),sd=a.std(0,ddof=1).tolist())
    return result

def completion_conditions(records):
    """Descriptive decomposition of the audited CIFAR service indicator."""
    groups=[]
    for energy in [10.,12.,16.,24.]:
        for guard in [False,True]:
            rows=choose(records,'cifar','coverage',energy,guard=guard)
            counts=dict(windows=0,empty=0,matching=0,nonjoint=0,energy_failures=0,
                        delivery_failures=0,byte_failures=0,volume_failures=0,
                        matching_nonjoint=0)
            for case in rows:
                cfg=case['config']
                for r in case['rounds']:
                    counts['windows']+=1
                    counts['empty']+=r['selected']==0
                    counts['matching']+=bool(r['energy_completion'])
                    counts['nonjoint']+=not r['joint']
                    counts['energy_failures']+=r['energy']>cfg['energy']
                    counts['delivery_failures']+=r['delivery']<.9
                    counts['byte_failures']+=r['bytes']>cfg['budget']
                    counts['volume_failures']+=r['selected']<cfg['kmin']
                    counts['matching_nonjoint']+=bool(r['energy_completion']) and not r['joint']
            assert counts['windows']==1200
            groups.append(dict(energy=energy,guard=guard,**counts))
    return groups
def analyse(audited=False):
    records=json.loads((ROOT/'analysis/v9_records.json').read_text()) if audited else audit()
    methods=['coverage','targetmatch','nocoverage','fedacg_qr','fedcbs_acg_qr','fedavg_qr']
    groups=[];primary=[];service=[];secondary=[]
    for ds in ['cifar','wisdm','ucihar']:
        for method in methods:
            for energy in [10.,12.,16.,24.] if ds=='cifar' else [12.,24.]:
                rows=choose(records,ds,method,energy)
                groups.append(dict(dataset=ds,method=method,energy=energy,mix=.5,guard=True,n=10,metrics=means(rows)))
        a=choose(records,ds,'coverage')
        for control in ['targetmatch','nocoverage','fedcbs_acg_qr']:
            b=choose(records,ds,control)
            diff=[100*(x['metrics']['macro_f1']-y['metrics']['macro_f1']) for x,y in zip(a,b)]
            primary.append(dict(dataset=ds,control=control,metric='macro_f1_pp',**paired(diff,ds+control,True)))
        for control in ['targetmatch','nocoverage','fedcbs_acg_qr','fedacg_qr','fedavg_qr']:
            b=choose(records,ds,control)
            for metric,scale in [('macro_f1',100),('minimum_f1',100),('balanced_accuracy',100),('bytes_mb',1),('energy_per_window',1),('examples_k',1),('joint',100),('never_selected',1)]:
                diff=[scale*(x['metrics'][metric]-y['metrics'][metric]) for x,y in zip(a,b)]
                secondary.append(dict(dataset=ds,control=control,metric=metric,**paired(diff,ds+control+metric)))
        for method in ['coverage','targetmatch']:
            for mix in [0.,1.]:
                rows=choose(records,ds,method,mix=mix)
                groups.append(dict(dataset=ds,method=method,energy=24.,mix=mix,guard=True,n=10,metrics=means(rows)))
    for energy in [10.,12.,16.,24.]:
        a=choose(records,'cifar','coverage',energy);b=choose(records,'cifar','coverage',energy,guard=False)
        groups.append(dict(dataset='cifar',method='coverage',energy=energy,mix=.5,guard=False,n=10,metrics=means(b)))
        diff=[100*(x['metrics']['joint']-y['metrics']['joint']) for x,y in zip(a,b)]
        service.append(dict(dataset='cifar',energy=energy,metric='joint_pp',**paired(diff,'guard'+str(energy),True)))
    assert len(primary)==9 and len(service)==4
    correct(primary);correct(service)
    diagnosis=json.loads((ROOT/'analysis/LOW_ENERGY_DIAGNOSIS.json').read_text())
    result=dict(status='complete',final_runs=len(records),validation_runs=336,final_windows=640*120,
        final_seeds=list(range(60,70)),validation_seeds=[26,27],groups=groups,primary_learning=primary,
        primary_service=service,secondary=secondary,initial_state_diagnosis=diagnosis,
        selection=json.loads((ROOT/'v9_selected_protocol.json').read_text()),
        completion_conditions=completion_conditions(records),
        uncertainty='Mean and seed standard deviation. Paired pointwise bootstrap intervals condition on the reused test populations. Holm correction applies only to the two registered families.',
        new_test_population=False)
    dump(ROOT/'analysis/V9_ANALYSIS.json',result)
    for filename,rows in [('v9_primary_learning.csv',primary),('v9_primary_service.csv',service),('v9_secondary_contrasts.csv',secondary)]:
        keys=[k for k in rows[0] if k!='differences']
        with (ROOT/'analysis'/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows({k:r[k] for k in keys} for r in rows)
    print('V9_REGISTERED_ANALYSIS_COMPLETE',len(records),flush=True)
    return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--audited',action='store_true');args=p.parse_args();analyse(args.audited)
