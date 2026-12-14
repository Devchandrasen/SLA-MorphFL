"""Final study fixed before its new test outcomes are observed."""
from dataclasses import asdict,replace
from collections import Counter
import hashlib,json
from control import Config
from study import ROOT,run_id,code_hash,savejson
from tuning_protocol import BASELINES

DATASETS=['cifar','wisdm','ucihar']
PRIMARY_SEEDS=list(range(40,50))
SECONDARY_SEEDS=list(range(40,45))

def build():
    selection=json.loads((ROOT/'selected_protocol.json').read_text())
    if selection['source_sha256']!=code_hash():raise RuntimeError('Selected source differs from final source')
    chosen=selection['selected'];cases={}
    def cfg(ds,method,seed,**kwargs):
        source=method if method in chosen[ds] else 'coverage'
        return Config(dataset=ds,method=method,seed=seed,**chosen[ds][source],**kwargs)
    def add(c,group):
        rid=run_id(c)
        if rid not in cases:cases[rid]=dict(config=asdict(c),run_id=rid,groups=[])
        if group not in cases[rid]['groups']:cases[rid]['groups'].append(group)
    for seed in PRIMARY_SEEDS:
        for ds in DATASETS:
            for attack in [0.,.1]:
                for method in list(BASELINES)+['coverage']:
                    add(cfg(ds,method,seed,attack=attack),'primary')
                main=cfg(ds,'coverage',seed,attack=attack)
                add(replace(main,coverage_strength=0.),'without_coverage')
                for strength in [0.,main.coverage_strength]:
                    for balance in [0.,.5]:
                        add(replace(main,coverage_strength=strength,balance_power=balance),'coverage_balance_factorial')
        for ds in ['cifar','wisdm']:
            for attack in [0.,.1]:
                main=cfg(ds,'coverage',seed,attack=attack)
                for operator in ['median','trimmed','krum']:
                    add(replace(main,aggregation_rule=operator),'robust_rules')
                for method in ['static','random','static_random','fixed1','noef','norobust']:
                    add(cfg(ds,method,seed,attack=attack),'system_ablation')
            base=cfg(ds,'coverage',seed)
            for rate in [1.,8.]:
                for legacy,recovery in [(False,True),(True,False),(False,False)]:
                    add(replace(base,rate=rate,legacy_admission=legacy,recovery=recovery),'admission_ablation')
    for seed in SECONDARY_SEEDS:
        for ds in DATASETS:
            for method in ['coverage','fedcbs_acg_qr','fedacg_qr']:
                base=cfg(ds,method,seed)
                for rate in [.1,.5,1.,8.]:add(replace(base,rate=rate),'link_rate')
                for drop in [.02,.06,.10,.20]:add(replace(base,drop=drop),'drop_rate')
                for alpha in [.1,.3,1.]:add(replace(base,alpha=alpha),'non_iid')
                for scale in [.9,1.,2.]:add(replace(base,budget=16e6*scale),'byte_budget')
                for scale in [.5,1.,2.]:add(replace(base,energy=24*scale),'energy_budget')
                add(replace(base,rate=.1,drop=.2,alpha=.1),'stress_corner')
        for method in ['coverage','fedcbs_acg_qr']:
            for attack in [0.,.05,.1,.2]:
                for trim in [0.,.05,.1,.2]:
                    add(cfg('cifar',method,seed,attack=attack,trim=trim),'attack_trim')
        for split in range(1,6):
            for method in ['coverage','fedacg_qr','fedcbs_acg_qr','hiflash_qr']:
                add(cfg('wisdm',method,seed,split_id=split),'subject_partitions')
    for seed in PRIMARY_SEEDS:
        for ds in DATASETS:
            for method in ['coverage','fedcbs_acg_qr','fedacg_qr']:
                add(cfg(ds,method,seed,rate=.1,drop=.2,alpha=.1),'stress_confirmation')
    rows=list(cases.values())
    rows.sort(key=lambda x:(0 if 'primary' in x['groups'] else 1 if 'without_coverage' in x['groups'] else 2,
                            x['config']['seed'],x['config']['dataset'],x['config']['attack'],x['config']['method']))
    sha=lambda p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    manifest=dict(protocol_date='2026-10-28',protocol_version=8,code_sha256=code_hash(),run_count=len(rows),
         cases=rows,group_counts=dict(Counter(g for row in rows for g in row['groups'])),
         selection_sha256=sha('selected_protocol.json'),revision_protocol_sha256=sha('revision_protocol.json'),
         extension_data_sha256=sha('data/prepared/extension_data_audit.json'),
         ucihar_data_sha256=sha('data/prepared/ucihar_data_audit.json'),
         seeds_primary=PRIMARY_SEEDS,seeds_secondary=SECONDARY_SEEDS,rounds_per_run=120,
         validation_seeds=[24,25],test_set_used_for_model_selection=False,
         prior_test_endpoint_was_observed_in_preceding_study={'cifar':True,'wisdm':True,'ucihar':False},
         paired_clean_primary_family='Nine two sided seed sign permutation macro F1 tests. Three comparators on three datasets. Holm correction.',
         paired_attack_primary_family='Nine attacked macro F1 tests. The same three comparators on three datasets. Separate Holm correction.',
         primary_comparators=['nocoverage','fedcbs_acg_qr','fedacg_qr'],
         robust_rule_control='Only aggregation_rule changes. The selected proposed FedACG backbone, controller and hyperparameters remain fixed.',
         work_comparison='Predeclared first checkpoint at or above each workload threshold. Include actual work and overshoot. Noncrossing runs are censored.',
         subject_partition_inference='Descriptive variation across five overlapping subject partitions, each averaged over five training seeds.')
    savejson(ROOT/'study_manifest.json',manifest)
    (ROOT/'STUDY_LOCK.sha256').write_text(sha('study_manifest.json')+'\n')
    print('FINAL_STUDY',len(rows),manifest['group_counts'],flush=True)

if __name__=='__main__':build()
