"""Register the bounded extension, lock its source and generate prospective cases."""
from pathlib import Path
from dataclasses import asdict,replace
from collections import defaultdict,Counter
import argparse,hashlib,json
import numpy as np
from control import Config
from study import code_hash,run_id,savejson

ROOT=Path(__file__).resolve().parent
DATASETS=['cifar','wisdm','ucihar']
METHODS=['coverage','targetmatch','nocoverage','fedacg_qr','fedcbs_acg_qr','fedavg_qr']
RATES=[.01,.05,.1,.2]
STRENGTHS={'cifar':[.25,.5,1.],'wisdm':[.125,.2,.25,.375,.5,.75,1.,1.5,2.],'ucihar':[.25,.5,1.]}
FINAL_SEEDS=list(range(60,70));VALIDATION_SEEDS=[26,27]

def register():
    plan=dict(protocol_version=9,registered_date='2026-11-03',
        reason='Authorised follow-up after observing v8. Assess a simpler target criterion and repair a resource-blind fallback. No claim of prospective registration for the completed v8 study.',
        source_sha256=code_hash(),new_test_population=False,new_training_seeds=FINAL_SEEDS,
        validation_seeds=VALIDATION_SEEDS,methods=METHODS,learning_rates=RATES,coverage_strengths=STRENGTHS,
        primary_target_mix=.5,sensitivity_target_mixes=[0.,1.],rounds=120,
        data_roles='Unchanged v8 training, validation and test populations. Fresh training partitions within the same training population.',
        target_matching='Q(S)=1-0.5*||mean_i p_i-target||_2^2. Greedy marginal increments are divided by maximum absolute increment. Replace only the log coverage criterion, retain the same utility and resource terms. This is a direct comparator, not a reproduction of On-Demand FL.',
        energy_completion='After the ordinary prefix and bounded link-only recovery both fail, solve the minimum predicted-energy K_min matching using one-bit links that meet the target with the full-capacity mean queue. Test that matching through the unchanged admission and precision checks. Apply the same guard to every synchronous method.',
        validation_selection='For every method rank finite two-seed candidates by mean final validation macro F1, then the minimum class F1, then lower learning rate and lower coverage coefficient. No test result or test class gate enters selection.',
        design='Complete seed blocks. Within every dataset and validation/final seed, randomise case execution order with seed 20261103. Pair initialisation, partition, epoch and network draws by training seed. Hardware and elapsed time are nuisance variables, not independent replicates.',
        final_design='Six methods, three datasets, energies 12 and 24 J, ten final seeds. CIFAR adds 10 and 16 J. A matched guard-off proposed control uses the same selected parameters at all four CIFAR energies. Two criterion rules add target mix zero and one at nominal 24 J with fixed selected hyperparameters.',
        planned_validation_runs=336,planned_final_runs=640,
        unit_of_inference='Stochastic training seed conditional on the reused test population. Ten seed blocks do not add people or independent test observations.',
        replication_rationale='Ten complete paired blocks, consistent with the preceding emulator study and a bounded compute budget. Report confidence intervals without claiming adequate power for small effects or population-level superiority.',
        primary_learning_family='Nine paired macro F1 contrasts at 24 J. Proposed versus targetmatch, nocoverage and FedCBS ACG on each dataset. Exact two-sided sign permutation under sign symmetry, Holm family correction at 0.05, and 20000 paired seed bootstrap samples for pointwise 95% intervals.',
        primary_service_family='Four CIFAR joint-compliance contrasts, guard on minus guard off, at 10,12,16,24 J. Exact paired sign permutation and a separate Holm correction. Bootstrap intervals condition on ten seed trajectories, not individual windows.',
        descriptive='All class scores, balanced accuracy, traffic, modelled energy, work, participation, target mix sensitivity and other method contrasts have descriptive intervals. No equivalence claims from nonsignificance.',
        stopping='Execute the fixed manifest. No performance-based stopping or grid expansion. Infrastructure retries keep the case and source unchanged. Scientific failures stay in the evidence and cannot silently disappear.',
        provenance='Preserve v8. Use a separate versioned source hash, raw checkpoints, complete event logs and validation records. Freeze selected parameters before creating final manifests.',
        accountable_authors='Named manuscript authors retain scientific and submission accountability. This protocol and implementation are Codex assisted.')
    path=ROOT/'V9_PROTOCOL.json';assert not path.exists()
    savejson(path,plan)
    (ROOT/'V9_SOURCE_LOCK.sha256').write_text(code_hash()+'\n')
    print('V9_PROTOCOL_REGISTERED',code_hash(),flush=True)

def add(cases,cfg,group):
    rid=run_id(cfg)
    if rid not in cases:cases[rid]=dict(run_id=rid,config=asdict(cfg),groups=[])
    if group not in cases[rid]['groups']:cases[rid]['groups'].append(group)

def ordered(cases):
    # Every block contains its competing methods before the next seed block.
    rng=np.random.default_rng(20261103);blocks=defaultdict(list)
    for case in cases.values():blocks[(case['config']['seed'],case['config']['dataset'])].append(case)
    keys=list(blocks);rng.shuffle(keys);rows=[]
    for key in keys:
        block=blocks[key];rng.shuffle(block);rows.extend(block)
    return rows

def base(ds,method,seed,**kwargs):
    loss='ce' if method=='fedavg_qr' else 'fedacg'
    return Config(dataset=ds,method=method,seed=seed,loss_name=loss,energy_completion=True,
                  coverage_rule='quadratic' if method=='targetmatch' else 'log',**kwargs)

def build_validation():
    plan=json.loads((ROOT/'V9_PROTOCOL.json').read_text());assert code_hash()==plan['source_sha256']
    cases={}
    for seed in VALIDATION_SEEDS:
        for ds in DATASETS:
            for method in METHODS:
                for lr in RATES:
                    for strength in STRENGTHS[ds] if method in ['coverage','targetmatch'] else [0.]:
                        add(cases,base(ds,method,seed,lr=lr,coverage_strength=strength,validation_only=True),'validation')
    assert len(cases)==plan['planned_validation_runs']
    savejson(ROOT/'v9_validation_manifest.json',dict(purpose='validation_only',code_sha256=code_hash(),
        protocol_sha256=hashlib.sha256((ROOT/'V9_PROTOCOL.json').read_bytes()).hexdigest(),cases=ordered(cases)))
    print('V9_VALIDATION_MANIFEST',len(cases),flush=True)

def select():
    manifest=json.loads((ROOT/'v9_validation_manifest.json').read_text());assert code_hash()==manifest['code_sha256']
    groups=defaultdict(list);records=[]
    for case in manifest['cases']:
        folder=ROOT/'validation_results'/case['run_id'];assert (folder/'DONE').exists(),case['run_id']
        r=json.loads((folder/'result.json').read_text());c=case['config']
        assert r['evaluation_subset']=='validation' and r['distinct_test_checkpoint_evaluations']==0
        assert r['code_sha256']==code_hash()
        groups[(c['dataset'],c['method'],c['lr'],c['coverage_strength'])].append(r)
        records.append(dict(run_id=case['run_id'],config=c,macro_f1=r['final_macro_f1'],
             minimum_class_f1=r['minimum_class_f1'],joint=r['joint_compliance']))
    chosen={}
    for ds in DATASETS:
        chosen[ds]={}
        for method in METHODS:
            options=[]
            for (d,m,lr,k),rows in groups.items():
                if d!=ds or m!=method:continue
                assert len(rows)==2
                key=(float(np.mean([r['final_macro_f1'] for r in rows])),min(r['minimum_class_f1'] for r in rows),-lr,-k)
                options.append((key,dict(lr=lr,coverage_strength=k)))
            chosen[ds][method]=max(options,key=lambda x:x[0])[1]
    savejson(ROOT/'v9_selected_protocol.json',dict(selected=chosen,source_sha256=code_hash(),
        validation_seeds=VALIDATION_SEEDS,final_seeds=FINAL_SEEDS,records=records,test_used=False))
    print('V9_VALIDATION_SELECTION_COMPLETE',json.dumps(chosen),flush=True)

def build_final():
    plan=json.loads((ROOT/'V9_PROTOCOL.json').read_text());selection=json.loads((ROOT/'v9_selected_protocol.json').read_text())
    assert code_hash()==plan['source_sha256']==selection['source_sha256']
    cases={}
    for seed in FINAL_SEEDS:
        for ds in DATASETS:
            for method in METHODS:
                cfg=base(ds,method,seed,**selection['selected'][ds][method])
                for energy in [10.,12.,16.,24.] if ds=='cifar' else [12.,24.]:
                    add(cases,replace(cfg,energy=energy),'energy_and_primary')
                    if method=='coverage':add(cases,replace(cfg,energy=energy,energy_completion=False),'guard_ablation')
                if method in ['coverage','targetmatch']:
                    for mix in [0.,1.]:add(cases,replace(cfg,coverage_target_mix=mix),'target_mix_sensitivity')
    # The guard ablation is needed only for the demonstrated CIFAR failure.
    cases={rid:c for rid,c in cases.items() if not ('guard_ablation' in c['groups'] and c['config']['dataset']!='cifar')}
    assert len(cases)==plan['planned_final_runs'],len(cases)
    savejson(ROOT/'v9_final_manifest.json',dict(purpose='final',code_sha256=code_hash(),cases=ordered(cases),
        selection_sha256=hashlib.sha256((ROOT/'v9_selected_protocol.json').read_bytes()).hexdigest(),
        group_counts=dict(Counter(g for c in cases.values() for g in c['groups']))))
    print('V9_FINAL_MANIFEST',len(cases),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['register','validation','select','final']);args=p.parse_args()
    {'register':register,'validation':build_validation,'select':select,'final':build_final}[args.step]()
