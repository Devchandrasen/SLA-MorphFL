from pathlib import Path
import json,zipfile,hashlib,itertools,collections,re
import numpy as np

root=Path(__file__).resolve().parent
out=root/'verification'
out.mkdir(exist_ok=True)
import argparse, datetime, io
parser = argparse.ArgumentParser(description='Recompute completion metrics from a local evidence archive')
parser.add_argument('archive', type=Path)
args = parser.parse_args()
if not __debug__:
    raise RuntimeError('Verification requires assertions. Run without -O.')
with zipfile.ZipFile(args.archive) as package:
    payload = package.read('frozen_v9_evidence.zip') if 'frozen_v9_evidence.zip' in package.namelist() else args.archive.read_bytes()
digest = hashlib.sha256(payload).hexdigest()
if digest != 'a747ec00522bd066adbe09e64a588597318024f8e6e6de5295d74a3a2d11eb4f':
    raise ValueError('The local evidence does not match the archived experiment')
arc = io.BytesIO(payload)
def metrics(r):
    cm=np.asarray(r['final_confusion'],dtype=float)
    support=cm.sum(1); den=support+cm.sum(0)
    f1=np.divide(2*np.diag(cm),den,out=np.zeros(len(cm)),where=den>0)
    return dict(macro_f1=float(f1.mean()),accuracy=float(np.trace(cm)/cm.sum()),
                minimum_f1=float(f1.min()),balanced_accuracy=float(np.mean(np.diag(cm)/support)),
                class_f1=f1, class_recall=np.diag(cm)/support, support=support,
                bytes_mb=r['bytes_total']/1e6,energy_per_window=r['energy_total']/120,
                examples_k=r['processed_training_examples']/1000,
                never_selected=float(np.count_nonzero(np.array(r['selections'])==0)),
                selection_jain=r['selection_jain'],joint=r['joint_compliance'],delivery=r['delivery_mean'],
                performance_mean=(r.get('fairness') or {}).get('mean'),performance_p10=(r.get('fairness') or {}).get('p10'),performance_jain=(r.get('fairness') or {}).get('jain'))
with zipfile.ZipFile(arc) as z:
    an=json.loads(z.read('analysis/V9_ANALYSIS.json'))
    manifest=json.loads(z.read('v9_final_manifest.json'))
    final={};validation=[]
    for name in z.namelist():
        if not (name.endswith('/result.json') and (name.startswith('results/') or name.startswith('validation_results/'))):continue
        r=json.loads(z.read(name));m=metrics(r)
        assert abs(m['macro_f1']-r['final_macro_f1'])<1e-12
        assert abs(m['accuracy']-r['final_accuracy'])<1e-12
        assert abs(m['minimum_f1']-r['minimum_class_f1'])<1e-12
        assert np.max(np.abs(m['class_f1']-r['final_per_class_f1']))<1e-12
        if name.startswith('results/'):
            rounds=[json.loads(v) for v in z.read(name.replace('result.json','rounds.jsonl')).splitlines()]
            assert len(rounds)==120
            assert abs(np.mean([q['joint'] for q in rounds])-m['joint'])<1e-12
            assert abs(sum(q['energy'] for q in rounds)-r['energy_total'])<1e-6
            assert sum(q['bytes'] for q in rounds)==r['bytes_total']
            assert sum(q['training_examples'] for q in rounds)==r['processed_training_examples']
            m.update(empty_fraction=np.mean([q['selected']==0 for q in rounds]),completion_fraction=np.mean([q['energy_completion'] for q in rounds]),control_ms=np.mean([q['control_s'] for q in rounds])*1000)
            final[r['run_id']]=dict(config=r['config'],metrics=m,rounds=rounds)
        else:
            assert r['distinct_test_checkpoint_evaluations']==0
            validation.append(r)
    for case in manifest['cases']:assert case['config']==final[case['run_id']]['config']
    assert len(final)==640 and len(validation)==336
    def cohort(ds,method,energy=24.,mix=.5,guard=True):
        a=[r for r in final.values() if (r['config']['dataset'],r['config']['method'],r['config']['energy'],r['config']['coverage_target_mix'],r['config']['energy_completion'])==(ds,method,energy,mix,guard)]
        a.sort(key=lambda r:r['config']['seed'])
        assert [r['config']['seed'] for r in a]==list(range(60,70))
        return a
    checked=0
    for g in an['groups']:
        a=cohort(g['dataset'],g['method'],g['energy'],g['mix'],g['guard'])
        for key,sm in g['metrics'].items():
            if key not in a[0]['metrics']:continue
            values=np.asarray([r['metrics'][key] for r in a])
            assert np.allclose(values.mean(0),sm['mean'],rtol=0,atol=1e-10),(g['dataset'],g['method'],key)
            assert np.allclose(values.std(0,ddof=1),sm['sd'],rtol=0,atol=1e-10)
            checked+=1
    checked_contrasts=[]
    signs=np.asarray(list(itertools.product([-1.,1.],repeat=10)))
    for family in ['primary_learning','primary_service']:
        ps=[]
        for r in an[family]:
            if family=='primary_learning':
                a=cohort(r['dataset'],'coverage');b=cohort(r['dataset'],r['control']);key=r['dataset']+r['control'];metric='macro_f1'
            else:
                a=cohort('cifar','coverage',r['energy']);b=cohort('cifar','coverage',r['energy'],guard=False);key='guard'+str(r['energy']);metric='joint'
            x=np.array([100*(v['metrics'][metric]-w['metrics'][metric]) for v,w in zip(a,b)])
            assert np.allclose(x,r['differences'],rtol=0,atol=1e-12)
            rng=np.random.default_rng(int(hashlib.sha256(('v9:'+key).encode()).hexdigest()[:16],16))
            boot=x[rng.integers(0,10,(20000,10))].mean(1)
            lo,hi=np.quantile(boot,[.025,.975]);p=np.mean(np.abs((signs*x).mean(1))>=abs(x.mean())-1e-12)
            for got,want in [(x.mean(),r['mean']),(lo,r['low']),(hi,r['high']),(p,r['p_exact'])]:assert abs(got-want)<1e-10
            ps.append(float(p))
            checked_contrasts.append(dict(family=family,dataset=r['dataset'],control=r.get('control'),energy=r.get('energy'),mean=float(x.mean()),low=float(lo),high=float(hi),p_exact=float(p)))
        order=np.argsort(ps,kind='stable');maxp=0
        for rank,idx in enumerate(order):
            maxp=max(maxp,(len(ps)-rank)*ps[idx])
            assert abs(min(1.,maxp)-an[family][idx]['p_holm'])<1e-12
    chosen={}
    for ds in ['cifar','wisdm','ucihar']:
        chosen[ds]={}
        for method in ['coverage','targetmatch','nocoverage','fedacg_qr','fedcbs_acg_qr','fedavg_qr']:
            grouped=collections.defaultdict(list)
            for r in validation:
                c=r['config']
                if c['dataset']==ds and c['method']==method:grouped[(c['lr'],c['coverage_strength'])].append(r)
            ranking=[]
            for (lr,k),rr in grouped.items():
                assert len(rr)==2
                ranking.append(((np.mean([r['final_macro_f1'] for r in rr]),min(r['minimum_class_f1'] for r in rr),-lr,-k),lr,k))
            best=max(ranking)
            chosen[ds][method]=dict(lr=best[1],coverage_strength=best[2])
    assert chosen==an['selection']['selected']
    low=[]
    for e in [10.,12.]:
        for method in ['coverage','targetmatch','fedacg_qr','fedcbs_acg_qr']:
            a=cohort('cifar',method,e)
            low.append(dict(energy=e,method=method,macro_f1_mean=float(np.mean([r['metrics']['macro_f1']*100 for r in a])),macro_f1_sd=float(np.std([r['metrics']['macro_f1']*100 for r in a],ddof=1)),joint_mean=float(np.mean([r['metrics']['joint']*100 for r in a])),matching_pct=float(np.mean([r['metrics']['completion_fraction']*100 for r in a]))))
    service12=cohort('cifar','coverage',12.)
    failed=[r for c in service12 for r in c['rounds'] if not r['joint']]
    assert len(failed)==10 and all(r['energy']>12 and r['delivery']>=.9 and r['selected']>=30 and r['bytes']<=16e6 for r in failed)
result=dict(status='passed',review_date=datetime.date.today().isoformat(),archive_sha256=digest,final_results_recomputed=640,validation_results_recomputed=336,final_window_aggregates_checked=76800,group_metric_summaries_checked=checked,registered_contrasts_recomputed=13,validation_selections_recomputed=18,primary_contrasts=checked_contrasts,low_energy_existing_comparisons=low,scope='Saved confusion matrices, final result records and window aggregates were checked locally. No new training, checkpoint evaluation or full attempt-level audit was run.')
(out/'independent_numerical_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ['primary_contrasts']},indent=2))
