"""Fixed validation grid and reproducible selection without test evaluation."""
from dataclasses import asdict,replace
from collections import defaultdict
import json
import numpy as np
from control import Config
from study import ROOT,run_id,code_hash,savejson

BASELINES={
    "fedavg_qr":"ce","hiflash_qr":"ce","ocean_qr":"ce",
    "fedlc_qr":"fedlc","fedlf_qr":"fedlf","fedacg_qr":"fedacg",
    "fedcbs_qr":"ce","fedcbs_acg_qr":"fedacg","nocoverage":"fedacg"
}
COVERAGE_GRID={
    'cifar':[.25,.5,1.],
    'wisdm':[.125,.2,.25,.375,.5,.75,1.,1.5,2.],
    'ucihar':[.25,.5,1.]
}

def build():
    cases={}
    def add(cfg,group):
        rid=run_id(cfg)
        if rid not in cases:cases[rid]=dict(config=asdict(cfg),run_id=rid,groups=[])
        if group not in cases[rid]["groups"]:cases[rid]["groups"].append(group)
    for seed in [24,25]:
        for ds in ["wisdm","cifar","ucihar"]:
            for lr in [.05,.1]:
                for method,loss in BASELINES.items():
                    add(Config(dataset=ds,method=method,loss_name=loss,seed=seed,lr=lr,validation_only=True),"baseline_tuning")
                for strength in COVERAGE_GRID[ds]:
                    for balance in [0.]:
                        add(Config(dataset=ds,method="coverage",loss_name="fedacg",seed=seed,lr=lr,
                                   validation_only=True,coverage_strength=strength,balance_power=balance),"controller_tuning")
    record=dict(purpose="validation_only",code_sha256=code_hash(),cases=list(cases.values()),
                final_seeds=list(range(40,50)),test_labels_used_for_selection=False,
                selection="Mean final validation macro F1 over seeds 24 and 25. Every class must have F1 at least 0.05 in each seed and joint compliance at least 0.95 for the proposed controller.",
                tie_break="Higher minimum class F1, then lower learning rate, coverage coefficient and balance exponent",
                candidates=dict(learning_rate=[.05,.1],coverage_strength=COVERAGE_GRID,balance_power=[0.]),
                search_history='The WISDM coverage grid was expanded on validation outcomes after no initial candidate met the unchanged class gate in both seeds. All initial candidates and results are retained. No current final test evaluation preceded this expansion.',
                controller_backend="FedACG lookahead and proximal local objective, with the same settings as the FedACG comparator",
                coverage_target="Half training class prior and half uniform class prior",
                budget_boundary="Training diagnostics and FedLF feature-centre forward passes are included in the compute energy proxy")
    savejson(ROOT/"tuning_manifest.json",record)
    print("TUNING_CASES",len(cases),flush=True)

def select():
    manifest=json.loads((ROOT/"tuning_manifest.json").read_text())
    if manifest["code_sha256"]!=code_hash():raise RuntimeError("Validation source changed")
    groups=defaultdict(list);records=[]
    for case in manifest["cases"]:
        folder=ROOT/"validation_results"/case["run_id"]
        if not (folder/"DONE").exists():
            raise RuntimeError("Validation run incomplete or failed: "+case["run_id"])
        r=json.loads((folder/"result.json").read_text());c=case["config"]
        if r["evaluation_subset"]!="validation" or r["distinct_test_checkpoint_evaluations"]!=0:
            raise RuntimeError("Test evaluation in validation study")
        if r["code_sha256"]!=manifest["code_sha256"]:raise RuntimeError("Validation source mismatch")
        key=(c["dataset"],c["method"],c["lr"],c["coverage_strength"],c["balance_power"])
        groups[key].append(r)
        records.append(dict(config=c,run_id=case["run_id"],macro_f1=r["final_macro_f1"],
                            accuracy=r["final_accuracy"],coverage=r["class_coverage"],
                            minimum_class_f1=r["minimum_class_f1"],per_class_f1=r["final_per_class_f1"]))
    chosen={};scores=[]
    for ds in ["cifar","wisdm","ucihar"]:
        chosen[ds]={}
        for method in list(BASELINES)+["coverage"]:
            candidates=[]
            for (dataset,name,lr,strength,balance),rows in groups.items():
                if dataset!=ds or name!=method:continue
                if len(rows)!=2:raise RuntimeError("Paired validation seeds missing")
                score=float(np.mean([r["final_macro_f1"] for r in rows]))
                minimum=min(r["minimum_class_f1"] for r in rows)
                coverage=all(r["class_coverage"]==1 for r in rows) and minimum>=.05
                feasible=all(r["joint_compliance"]>=.95 for r in rows) if method=="coverage" else True
                candidates.append(((int(coverage) if method=="coverage" else 0,int(feasible),score,minimum,-lr,-strength,-balance),(lr,strength,balance)))
                scores.append(dict(dataset=ds,method=method,lr=lr,coverage_strength=strength,balance_power=balance,
                                   mean_validation_macro_f1=score,minimum_class_f1=minimum,
                                   full_class_coverage=coverage,service_feasible=feasible))
            if not candidates:raise RuntimeError("No validation candidate for "+method)
            ranking,params=max(candidates)
            lr,strength,balance=params
            loss="fedacg" if method=="coverage" else BASELINES[method]
            chosen[ds][method]=dict(lr=lr,coverage_strength=strength,balance_power=balance,loss_name=loss)
            if method=="coverage" and (ranking[0]!=1 or ranking[1]!=1):
                raise RuntimeError("Coverage or nominal service validation gate not satisfied for "+ds)
    savejson(ROOT/"selected_protocol.json",dict(selected=chosen,scores=scores,validation_records=records,
            source_sha256=code_hash(),test_set_used_for_selection=False,validation_seeds=[24,25],
            final_seeds=list(range(40,50))))
    print("SELECTED_PROTOCOL",json.dumps(chosen),flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--select",action="store_true");a=p.parse_args()
    select() if a.select else build()
