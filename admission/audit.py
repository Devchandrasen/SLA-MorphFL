"""Audit the completed extension against its fixed cases and executed event ledgers."""
from pathlib import Path
import csv,gzip,hashlib,json
import numpy as np
import torch
from checkpoint_io import load_checkpoint
from study import code_hash,run_id
from control import Config

ROOT=Path(__file__).resolve().parent
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def confusion_metrics(matrix):
    a=np.asarray(matrix,dtype=float);tp=np.diag(a);support=a.sum(1)
    assert np.all(support>0)
    den=a.sum(0)+support
    f1=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)
    return dict(accuracy=float(tp.sum()/a.sum()),macro_f1=float(f1.mean()),balanced_accuracy=float((tp/support).mean()),
                minimum_f1=float(f1.min()),class_f1=f1.tolist(),class_recall=(tp/support).tolist(),support=support.tolist())

def audit():
    from validate import validate
    validate()
    for name,expected in {'data/prepared/wisdm_subjects.npy': '6ed47287b69302ee6923e189a43c61fc5c2d17951a2a3c7f35e10fa1b469737f', 'data/prepared/ucihar_subjects.npy': '1c25c3366372fc6a2a4b5632186b344e750b4854b50f5d2db0dc412ee597c1c3'}.items():assert sha(ROOT/name)==expected
    torch.set_num_threads(1)
    all_cases=[];fingerprints={};initials={};history={};partitions={};ledger=[]
    for phase,total in [('final',100)]:
        manifest=json.loads((ROOT/'manifest.json').read_text())
        assert manifest['code_sha256']==code_hash() and len(manifest['cases'])==total
        base=ROOT/('validation_results' if phase=='validation' else 'results')
        for index,c in enumerate(manifest['cases']):
            rid=c['run_id'];folder=base/rid;cfg=Config(**c['config'])
            assert (folder/'DONE').read_text()==rid and not (folder/'FAILED.json').exists(),rid
            assert run_id(cfg)==rid
            result=json.loads((folder/'result.json').read_text());prov=json.loads((folder/'provenance.json').read_text())
            assert result['config']==c['config'] and result['code_sha256']==code_hash()==prov['code_sha256']
            assert result['evaluation_subset']==('validation' if phase=='validation' else 'test')
            if phase=='validation':assert result['distinct_test_checkpoint_evaluations']==0
            key=(cfg.dataset,cfg.seed)
            if key in initials:assert initials[key]==prov['initial_model_sha256']
            initials[key]=prov['initial_model_sha256']
            split_name=f'{cfg.dataset}_split_{cfg.seed}.json'
            if split_name not in partitions:
                split=json.loads((ROOT/'data/prepared'/split_name).read_text());labels=np.load(ROOT/'data/prepared'/f'{cfg.dataset}_y.npy')
                classes=10 if cfg.dataset=='cifar' else 6
                hist=np.stack([np.bincount(labels[a],minlength=classes) for a in split['clients']])
                partitions[split_name]=dict(n=hist.sum(1).tolist(),hist=hist.tolist(),split_sha256=sha(ROOT/'data/prepared'/split_name))
            hist=np.asarray(partitions[split_name]['hist']);n=hist.sum(1)
            rs=[json.loads(line) for line in (folder/'rounds.jsonl').read_text().splitlines()]
            assert len(rs)==120 and [r['round'] for r in rs]==list(range(120))
            sums=[dict(bytes=0,energy=0.,selected=0,delivered=0,examples=0,batches=0,
                       selected_hist=np.zeros(hist.shape[1],int),delivered_hist=np.zeros(hist.shape[1],int),
                       retained_hist=np.zeros(hist.shape[1],int)) for _ in rs]
            counts=np.zeros(600,int);active=np.zeros((120,600),bool)
            rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,80477]));rng.random(600);power=rng.uniform(.8,1.4,600)
            ep=[np.random.default_rng(np.random.SeedSequence([cfg.seed,t,33417])).integers(1,4,600) for t in range(120)]
            loads=np.zeros((120,12),int)
            with gzip.open(folder/'events.jsonl.gz','rt') as f:
                for line in f:
                    e=json.loads(line);t=e['round'];i=e['client'];r=sums[t]
                    j=e['endpoint']
                    assert 0<=j<12
                    loads[t,j]+=1
                    assert loads[t,j]<=cfg.capacity
                    assert not active[t,i];active[t,i]=True;counts[i]+=1
                    assert e['emitted_bytes']==sum(a['bytes'] for a in e['attempts'])
                    expected=float(cfg.training_energy(n[i],ep[t][i])+power[i]*sum(a['duration_s'] for a in e['attempts']))
                    assert abs(expected-e['energy'])<1e-8,(rid,t,'energy')
                    if e['delivered']:assert 0<=e['latency_s']<=cfg.deadline
                    r['bytes']+=e['emitted_bytes'];r['energy']+=e['energy'];r['selected']+=1;r['delivered']+=bool(e['delivered'])
                    r['examples']+=ep[t][i]*n[i];r['batches']+=ep[t][i]*int(np.ceil(n[i]/64))
                    r['selected_hist']+=hist[i]
                    if e['delivered']:r['delivered_hist']+=hist[i]
                    if e['filter_retained']:r['retained_hist']+=hist[i]
            for t,(s,r) in enumerate(zip(sums,rs)):
                assert s['bytes']==r['update_bytes'] and abs(s['energy']-r['energy'])<1e-5
                assert s['selected']==r['selected'] and s['delivered']==r['delivered']
                assert s['examples']==r['training_examples'] and s['batches']==r['optimizer_minibatches']
                for h in ['selected_hist','delivered_hist','retained_hist']:
                    assert s[h].tolist()==r[h.replace('_hist','_class_hist')]
                assert r['bytes']==r['control_bytes']+r['update_bytes']
                delivery=s['delivered']/s['selected'] if s['selected'] else 0.
                assert abs(delivery-r['delivery'])<1e-12
                assert r['joint']==bool(s['selected']>=cfg.kmin and delivery>=.9 and r['bytes']<=cfg.budget and r['energy']<=cfg.energy)
                if r['energy_completion']:
                    assert r['selected']==cfg.kmin and r['completion_onebit_energy']<=cfg.energy
                    assert r['predicted_energy']<=cfg.energy+1e-10 and r['predicted_delivery']>=.9-1e-12
            assert counts.tolist()==result['selections']
            assert result['bytes_total']==sum(r['bytes'] for r in rs)
            assert abs(result['energy_total']-sum(r['energy'] for r in rs))<1e-6
            assert abs(result['joint_compliance']-np.mean([r['joint'] for r in rs]))<1e-12
            checkpoint=load_checkpoint(folder/'checkpoint_120.pt',map_location='cpu')
            assert torch.isfinite(checkpoint['vector']).all() and checkpoint['config']==c['config']
            endpoint=checkpoint['validation' if phase=='validation' else 'test']
            assert endpoint['confusion']==result['final_confusion']
            metrics=confusion_metrics(result['final_confusion'])
            assert abs(metrics['macro_f1']-result['final_macro_f1'])<1e-12
            assert abs(metrics['accuracy']-result['final_accuracy'])<1e-12
            if phase=='final':
                gaps=[]
                for i in range(600):
                    positions=np.flatnonzero(active[:,i]);gaps.append(int(np.diff(np.r_[-1,positions,120]).max()-1))
                history[rid]=dict(counts=counts.tolist(),longest_gaps=gaps,event_sha256=sha(folder/'events.jsonl.gz'))
                metrics.update(energy_per_window=result['energy_total']/120,bytes_mb=result['bytes_total']/1e6,
                    examples_k=result['processed_training_examples']/1000,never_selected=int(np.sum(counts==0)),
                    mean_longest_gap=float(np.mean(gaps)),selection_jain=result['selection_jain'],joint=result['joint_compliance'],
                    empty_fraction=float(np.mean([r['selected']==0 for r in rs])),
                    completion_fraction=float(np.mean([r['energy_completion'] for r in rs])),
                    delivery=result['delivery_mean'],control_ms=float(np.mean([r['control_s'] for r in rs]))*1000,
                    performance_mean=result['fairness']['mean'],performance_p10=result['fairness']['p10'],
                    performance_jain=result['fairness']['jain'])
                all_cases.append(dict(**c,result=result,metrics=metrics,rounds=rs))
            for step in (30,60,90):
                name=f'checkpoint_{step:03d}.pt'
                cp=load_checkpoint(folder/name,map_location='cpu')
                assert torch.isfinite(cp['vector']).all() and cp['config']==c['config']
                fingerprints[str(folder.relative_to(ROOT)/name)]=sha(folder/name)
            for filename in ['result.json','provenance.json','rounds.jsonl','events.jsonl.gz','checkpoint_120.pt']:
                fingerprints[str(folder.relative_to(ROOT)/filename)]=sha(folder/filename)
            ledger.append(dict(phase=phase,run_id=rid,windows=120,selected_events=int(counts.sum()),max_load=int(loads.max()),capacity=cfg.capacity,full_endpoints=int(np.sum(loads==cfg.capacity)),windows_full=int(np.sum(loads.max(1)==cfg.capacity)),passed=True))
            if (index+1)%40==0:print('AUDIT_PROGRESS',phase,index+1,total,flush=True)
    dump(ROOT/'analysis/partition_histograms.json',partitions)
    dump(ROOT/'analysis/participation_histories.json',history)
    dump(ROOT/'analysis/records.json',all_cases)
    dump(ROOT/'analysis/LEDGER_CHECK.json',dict(status='passed',validation_runs=0,final_runs=100,
        windows=12000,source_sha256=code_hash(),files=fingerprints,ledger=ledger))
    print('LEDGER_AND_CHECKPOINT_AUDIT_PASSED',len(all_cases),flush=True)
    return all_cases

if __name__=='__main__':audit()
