"""Audit every final run and derive publication data from frozen records."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,hashlib,itertools,json
import numpy as np
from control import Config
from study import code_hash,run_id
from analyze import Study as PreviousStudy,sha,dump,writecsv,holm
from checkpoint_io import load_checkpoint
from wire import CONTROL_BYTES,WIRE_OVERHEAD
from wire import packed_length
from models import make_model,Layout

ROOT=Path(__file__).resolve().parent
COMPARATORS=["nocoverage","fedcbs_acg_qr","fedacg_qr"]
ATTACK_COMPARATORS=COMPARATORS
LABELS={"coverage":"SLA MorphFL","sla":"Volume utility","fedavg":"FedAvg FP32","hiflash":"HiFL A FP32",
        "fedavg_q":"FedAvg Q","hiflash_q":"HiFL A Q","fedavg_qr":"FedAvg QR","hiflash_qr":"HiFL A QR",
        "ocean_qr":"OCEAN A QR","fedlc_qr":"FedLC QR","fedlf_qr":"FedLF QR","fedacg_qr":"FedACG QR",
        "nocoverage":"Without coverage","fedcbs_qr":"FedCBS QR","fedcbs_acg_qr":"FedCBS ACG QR",
        "coverage_fixed_off":"Coverage off, fixed LR",
        "static":"Static assignment","random":"Random ranking","static_random":"Static and random ranking",
        "fixed1":"One bit","noef":"Without error feedback","norobust":"Without filtering",
        "median":"Coordinate median","trimmed":"Trimmed mean","krum":"Krum"}

def paired(differences):
    x=np.asarray(differences,dtype=float)
    if not len(x) or not np.isfinite(x).all():raise ValueError("Incomplete paired endpoint")
    rng=np.random.default_rng(20261028)
    estimates=x[rng.integers(0,len(x),(20000,len(x)))].mean(1)
    signs=np.array(list(itertools.product([-1.,1.],repeat=len(x))))
    p=float(np.mean(np.abs((signs*x).mean(1))>=abs(x.mean())-1e-12))
    return dict(n=len(x),effect=float(x.mean()),ci_low=float(np.quantile(estimates,.025)),
                ci_high=float(np.quantile(estimates,.975)),p_exact=p)

def mean_sd(values):
    x=np.asarray(values,dtype=float)
    if not len(x) or not np.isfinite(x).all():raise ValueError("Nonfinite descriptive endpoint")
    return dict(n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else 0.,
                median=float(np.median(x)),minimum=float(x.min()),maximum=float(x.max()))

class Study:
    def __init__(self,audit=True):
        self.root=ROOT;self.out=ROOT/"analysis";self.out.mkdir(exist_ok=True)
        self.manifest=json.loads((ROOT/"study_manifest.json").read_text())
        self.selection=json.loads((ROOT/"selected_protocol.json").read_text())
        source_data=json.loads((ROOT/"data/prepared/data_audit.json").read_text())
        for filename,expected in source_data["prepared_sha256"].items():
            if sha(ROOT/"data/prepared"/filename)!=expected:raise RuntimeError("Prepared data array hash mismatch")
        if sha(ROOT/"study_manifest.json")!=(ROOT/"STUDY_LOCK.sha256").read_text().strip():raise RuntimeError("Manifest lock mismatch")
        if code_hash()!=self.manifest["code_sha256"]:raise RuntimeError("Training source changed")
        if sha(ROOT/"selected_protocol.json")!=self.manifest["selection_sha256"]:raise RuntimeError("Validation selection changed")
        if sha(ROOT/"data/prepared/extension_data_audit.json")!=self.manifest["extension_data_sha256"]:raise RuntimeError("Data extension audit changed")
        if sha(ROOT/"data/prepared/ucihar_data_audit.json")!=self.manifest["ucihar_data_sha256"]:raise RuntimeError("UCI HAR data audit changed")
        if sha(ROOT/'revision_protocol.json')!=self.manifest['revision_protocol_sha256']:raise RuntimeError('Protocol changed')
        self.cases=[];self.rounds={};self.data_cache={};self.initial={};self.hashes={}
        self.message_lengths={ds:{q:packed_length(Layout(make_model(ds)),q)+WIRE_OVERHEAD for q in [1,2,4,8,32]} for ds in ['cifar','wisdm','ucihar']}
        ledger=[];checkpoint_checks=[];failures=[]
        for c in self.manifest["cases"]:
            folder=ROOT/"results"/c["run_id"]
            if (folder/"FAILED.json").exists() or not (folder/"DONE").exists():failures.append(c["run_id"]);continue
            cfg=Config(**c["config"])
            if run_id(cfg)!=c["run_id"]:raise RuntimeError("Run identity does not match frozen inputs")
            result=json.loads((folder/"result.json").read_text())
            if result["pilot"] or result["evaluation_subset"]!="test":raise RuntimeError("Nonfinal run in final analysis")
            if result["config"]!=c["config"] or result["code_sha256"]!=code_hash():raise RuntimeError("Run source or configuration mismatch")
            rounds=[json.loads(line) for line in (folder/"rounds.jsonl").read_text().splitlines()]
            if len(rounds)!=cfg.rounds or [r["round"] for r in rounds]!=list(range(cfg.rounds)):raise RuntimeError("Missing or duplicated windows")
            if result["bytes_total"]!=sum(r["bytes"] for r in rounds):raise RuntimeError("Uplink total mismatch")
            if abs(result["energy_total"]-sum(r["energy"] for r in rounds))>1e-6:raise RuntimeError("Energy total mismatch")
            if result["final_accuracy"]!=rounds[-1]["accuracy"] or result["final_macro_f1"]!=rounds[-1]["macro_f1"]:raise RuntimeError("Endpoint mismatch")
            cm=np.array(result["final_confusion"],dtype=int)
            if cm.shape!=(10 if cfg.dataset=="cifar" else 6,)*2 or (cm<0).any():raise RuntimeError("Invalid confusion matrix")
            tp=cm.diagonal();den=cm.sum(0)+cm.sum(1)
            f1=np.divide(2*tp,den,out=np.zeros(len(tp)),where=den>0)
            if abs(tp.sum()/cm.sum()-result["final_accuracy"])>1e-12 or abs(f1.mean()-result["final_macro_f1"])>1e-12:raise RuntimeError("Confusion-derived metrics mismatch")
            if not np.allclose(f1,result["final_per_class_f1"],atol=1e-12):raise RuntimeError("Per class F1 mismatch")
            split,hist=self.data(cfg)
            if cm.sum()!=len(split["test"]):raise RuntimeError("Wrong test support")
            if cm.sum(1).tolist()!=split["_test_support"]:raise RuntimeError("Per class test support mismatch")
            provenance=json.loads((folder/"provenance.json").read_text());key=(cfg.dataset,cfg.seed)
            first=provenance["initial_model_sha256"]
            if key in self.initial and self.initial[key]!=first:raise RuntimeError("Initialisation is not paired")
            self.initial[key]=first
            for r in rounds:
                joint=r["selected"]>=cfg.kmin and r["delivery"]>=.9 and r["bytes"]<=cfg.budget and r["energy"]<=cfg.energy
                if r["joint"]!=joint:raise RuntimeError("Joint service definition mismatch")
                if r["bytes"]!=r["control_bytes"]+r["update_bytes"]:raise RuntimeError("Byte components mismatch")
                if sum(r['q_histogram'])!=r['selected']:raise RuntimeError('Precision count mismatch')
                if r["latency_p95_s"] is not None and r["latency_p95_s"]>cfg.deadline+1e-10:raise RuntimeError("Delivered latency exceeds deadline")
                for name in ["accuracy","macro_f1","delivery","energy","execution_s"]:
                    if not np.isfinite(r[name]):raise RuntimeError("Nonfinite window metric")
            metrics=PreviousStudy.derive(self,result,rounds)
            metrics.update(minimum_class_f1=float(f1.min()),class_coverage=float(np.mean(tp>0)),
                           balanced_accuracy=float(np.divide(tp,cm.sum(1),out=np.zeros(len(tp)),where=cm.sum(1)>0).mean()))
            metrics.update({f"class_f1_{i}":float(v) for i,v in enumerate(f1)})
            metrics.update(processed_training_examples=result['processed_training_examples'],
                           optimizer_minibatches=result['optimizer_minibatches'],
                           recovery_windows=sum(r['admission_recovery'] for r in rounds))
            precision=np.sum([r['q_histogram'] for r in rounds],axis=0)
            metrics.update({f'precision_{q}_fraction':float(precision[i]/precision.sum()) if precision.sum() else None for i,q in enumerate([1,2,4,8,32])})
            for i in range(len(tp)):
                metrics[f'class_recall_{i}']=float(tp[i]/cm[i].sum()) if cm[i].sum() else 0.
            entry={**c,"result":result,"metrics":metrics}
            self.cases.append(entry);self.rounds[c["run_id"]]=rounds
            if audit:ledger.append(self.audit_events(entry,folder,rounds,split,hist))
            final=load_checkpoint(folder/"checkpoint_120.pt",map_location="cpu")
            import torch
            if not torch.isfinite(final["vector"]).all():raise RuntimeError("Nonfinite checkpoint")
            if final["test"]["confusion"]!=result["final_confusion"]:raise RuntimeError("Checkpoint metadata mismatch")
            checkpoint_checks.append(dict(run_id=c["run_id"],finite=True,confusion_matches=True,
                                          sha256=sha(folder/"checkpoint_120.pt")))
            del final
            for name in ["result.json","rounds.jsonl","provenance.json","events.jsonl.gz"]:
                self.hashes[str(Path("results")/c["run_id"]/name)]=sha(folder/name)
        if failures:
            dump(self.out/"incomplete_cases.json",dict(planned=len(self.manifest["cases"]),incomplete=failures))
            raise RuntimeError(f"Final analysis requires all planned cases. Missing or failed cases: {len(failures)}")
        if audit:writecsv(self.out/"event_ledger_audit.csv",ledger)
        dump(self.out/"checkpoint_integrity.json",dict(n=len(checkpoint_checks),all_finite=True,records=checkpoint_checks))
        writecsv(self.out/"run_endpoints.csv",[{**c["config"],"run_id":c["run_id"],"groups":";".join(c["groups"]),**c["metrics"]} for c in self.cases])
        dump(self.out/"records.json",self.cases)

    def data(self,cfg):
        key=(cfg.dataset,cfg.seed,cfg.alpha,cfg.split_id)
        if key not in self.data_cache:
            suffix="" if cfg.alpha==.3 else "_alpha"+str(cfg.alpha).replace(".","p")
            if cfg.split_id:suffix+="_subject"+str(cfg.split_id)
            split=json.loads((ROOT/"data/prepared"/f"{cfg.dataset}_split_{cfg.seed}{suffix}.json").read_text())
            labels=np.load(ROOT/"data/prepared"/f"{cfg.dataset}_y.npy")
            classes=10 if cfg.dataset=="cifar" else 6
            hist=np.stack([np.bincount(labels[np.array(client)],minlength=classes) for client in split["clients"]])
            split["_test_support"]=np.bincount(labels[np.array(split["test"])],minlength=classes).tolist()
            self.data_cache[key]=(split,hist)
        return self.data_cache[key]

    def audit_events(self,c,folder,rounds,split,hist):
        cfg=Config(**c["config"]);n=hist.sum(1)
        sums=[dict(bytes=0,energy=0.,selected=0,delivered=0,selected_hist=np.zeros(hist.shape[1],int),
                   delivered_hist=np.zeros(hist.shape[1],int),retained_hist=np.zeros(hist.shape[1],int)) for _ in rounds]
        rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,80477]));available=rng.random(600)<.35/(.35+.08)
        power=rng.uniform(.8,1.4,600)
        epochs=[np.random.default_rng(np.random.SeedSequence([cfg.seed,t,33417])).integers(1,4,600) for t in range(cfg.rounds)]
        group_attacks=defaultdict(list)
        with gzip.open(folder/"events.jsonl.gz","rt",encoding="utf-8") as f:
            for line in f:
                event=json.loads(line);r=sums[event["round"]];i=event["client"];t=event["round"]
                if event['message_bytes']!=self.message_lengths[cfg.dataset][event['q']]:raise RuntimeError('Packed model wire length mismatch')
                if event["emitted_bytes"]!=sum(a["bytes"] for a in event["attempts"]):raise RuntimeError("Attempt byte mismatch")
                if len(event["attempts"])>3:raise RuntimeError("Attempt cap violated")
                for attempt in event['attempts']:
                    full=event['message_bytes']/event['rate_bytes_s']
                    duration=min(full,max(0,cfg.deadline-attempt['start_s']))
                    emitted=event['message_bytes'] if duration>=full else int(np.floor(duration*event['rate_bytes_s']))
                    if abs(duration-attempt['duration_s'])>1e-12 or emitted!=attempt['bytes']:raise RuntimeError('Interrupted attempt reconstruction mismatch')
                expected=float(cfg.training_energy(n[i],epochs[t][i])+power[i]*sum(a["duration_s"] for a in event["attempts"]))
                if abs(expected-event["energy"])>1e-8:raise RuntimeError("Energy reconstruction mismatch")
                if event["delivered"] and not 0<=event["latency_s"]<=cfg.deadline:raise RuntimeError("Delivered event deadline mismatch")
                r["bytes"]+=event["emitted_bytes"];r["energy"]+=event["energy"];r["selected"]+=1
                r["delivered"]+=event["delivered"];r["selected_hist"]+=hist[i]
                if event["delivered"]:
                    r["delivered_hist"]+=hist[i]
                    group_attacks[(t,event["endpoint"])].append(event["malicious"])
                    if event["filter_retained"]:r["retained_hist"]+=hist[i]
        for t,(actual,r) in enumerate(zip(sums,rounds)):
            if t:
                rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,t,88171]));u=rng.random(600)
                available=np.where(available,u>=.08,u<.35)
            control=int(available.sum())*CONTROL_BYTES+(600*(hist.shape[1]*4+WIRE_OVERHEAD) if t==0 else 0)
            if r["control_bytes"]!=control:raise RuntimeError("Authenticated telemetry and registration ledger mismatch")
            if actual["bytes"]!=r["update_bytes"] or actual["selected"]!=r["selected"] or actual["delivered"]!=r["delivered"] or abs(actual["energy"]-r["energy"])>1e-5:raise RuntimeError("Event and window ledger mismatch")
            for key in ["selected_hist","delivered_hist","retained_hist"]:
                if actual[key].tolist()!=r[key.replace("_hist","_class_hist")]:raise RuntimeError("Class representation ledger mismatch")
        for key in ["selected_class_hist","delivered_class_hist","retained_class_hist"]:
            if np.sum([r[key] for r in rounds],axis=0).tolist()!=c["result"][key]:raise RuntimeError("Summary class ledger mismatch")
        fractions=[sum(v)/len(v) for v in group_attacks.values()]
        return dict(run_id=c["run_id"],windows=len(rounds),event_ledger_matches=True,class_ledgers_match=True,
                    energy_reconstructed=True,registration_reconstructed=True,
                    group_malicious_mean=float(np.mean(fractions)) if fractions else None,
                    group_malicious_p95=float(np.quantile(fractions,.95)) if fractions else None)

    def select(self,group=None,**filters):
        return sorted([c for c in self.cases if (group is None or group in c["groups"])
                       and all(c["config"].get(k)==v for k,v in filters.items())],key=lambda c:c["config"]["seed"])

    def nominal(self,method,ds,attack=0.):
        rows=self.select("primary",dataset=ds,method=method,attack=attack)
        if [c["config"]["seed"] for c in rows]!=list(range(40,50)):raise RuntimeError("Primary seed cohort mismatch")
        return rows

    def values(self,rows,metric):return np.array([c["metrics"][metric] for c in rows],float)

    def inference(self):
        primary=[];secondary=[];attacked=[]
        for ds in ["cifar","wisdm","ucihar"]:
            a=self.nominal("coverage",ds)
            for control in COMPARATORS:
                b=self.nominal(control,ds)
                primary.append(dict(family="clean_macro_f1",dataset=ds,control=control,metric="final_macro_f1",
                                    **paired(100*(self.values(a,"final_macro_f1")-self.values(b,"final_macro_f1")))))
                for key,scale in [("final_accuracy",100.),("bytes_total",1e-6),("energy_mean",1.)]:
                    secondary.append(dict(family="descriptive_paired",dataset=ds,control=control,metric=key,
                                          **paired(scale*(self.values(a,key)-self.values(b,key)))))
            a=self.nominal("coverage",ds,.1)
            for control in ATTACK_COMPARATORS:
                b=self.nominal(control,ds,.1)
                attacked.append(dict(family="attacked_macro_f1",dataset=ds,control=control,metric="final_macro_f1",
                                      **paired(100*(self.values(a,"final_macro_f1")-self.values(b,"final_macro_f1")))))
        for family in [primary,attacked]:
            for r,p in zip(family,holm([r["p_exact"] for r in family])):r["p_holm"]=p
        writecsv(self.out/"paired_inference.csv",primary+attacked+secondary)
        self.inferences=primary+attacked+secondary
        factors=[]
        for ds in ["cifar","wisdm","ucihar"]:
            strength=self.selection["selected"][ds]["coverage"]["coverage_strength"]
            for attack in [0.,.1]:
                cells={}
                for cov in [0.,strength]:
                    for beta in [0.,.5]:
                        rows=self.select("coverage_balance_factorial",dataset=ds,attack=attack,coverage_strength=cov,balance_power=beta)
                        if len(rows)!=10:raise RuntimeError("Incomplete factorial cell")
                        cells[(cov,beta)]=100*self.values(rows,"final_macro_f1")
                c=cells
                contrasts=dict(coverage=.5*((c[strength,0.]-c[0.,0.])+(c[strength,.5]-c[0.,.5])),
                               weighting=.5*((c[0.,.5]-c[0.,0.])+(c[strength,.5]-c[strength,0.])),
                               interaction=c[strength,.5]-c[strength,0.]-c[0.,.5]+c[0.,0.])
                for name,delta in contrasts.items():factors.append(dict(dataset=ds,attack=attack,contrast=name,**paired(delta)))
        writecsv(self.out/"factorial_effects.csv",factors)

    def partition_diagnostics(self):
        """Store derived supports so compact archives need no raw arrays."""
        populations=[];shards=[];allocations=[]
        for ds in ['cifar','wisdm','ucihar']:
            cfg=Config(**self.nominal('coverage',ds)[0]['config'])
            split,hist=self.data(cfg);labels=np.load(ROOT/'data/prepared'/f'{ds}_y.npy')
            for name,ids in [('Training',np.concatenate(split['clients'])),('Validation',split['validation']),('Test',split['test'])]:
                h=np.bincount(labels[np.asarray(ids,dtype=int)],minlength=hist.shape[1])
                populations.append(dict(dataset=ds,population=name,size=len(ids),supports=h.tolist()))
            for alpha in [.1,.3,1.]:
                sizes=[];entropy=[];distinct=[];moves=[]
                for seed in range(40,50):
                    s,h=self.data(Config(dataset=ds,seed=seed,alpha=alpha));n=h.sum(1);p=h/n[:,None]
                    sizes.extend(n.tolist());entropy.extend((-(p*np.log(np.maximum(p,1e-300))).sum(1)/np.log(h.shape[1])).tolist())
                    distinct.extend((h>0).sum(1).tolist());moves.append(s['minimum_count_repair_moves'])
                shards.append(dict(dataset=ds,alpha=alpha,minimum=min(sizes),median=float(np.median(sizes)),maximum=max(sizes),
                                   entropy=float(np.mean(entropy)),classes=float(np.mean(distinct)),repair_moves=float(np.mean(moves))))
        labels=np.load(ROOT/'data/prepared/wisdm_y.npy')
        for sid in range(6):
            split,h=self.data(Config(dataset='wisdm',seed=40,split_id=sid))
            for name,ids in [('Training',np.concatenate(split['clients'])),('Validation',split['validation']),('Test',split['test'])]:
                allocations.append(dict(split_id=sid,population=name,size=len(ids),supports=np.bincount(labels[np.asarray(ids,dtype=int)],minlength=6).tolist()))
        uci=json.loads((ROOT/'data/prepared/ucihar_data_audit.json').read_text())
        dump(self.out/'partition_diagnostics.json',dict(primary_seed=40,populations=populations,shards=shards,
             wisdm_allocations=allocations,ucihar_subjects=uci['split_subjects']))

    def workload_outputs(self):
        thresholds=json.loads((ROOT/'revision_protocol.json').read_text())['secondary_work_thresholds_examples']
        records=[];contrasts=[]
        for c in [r for r in self.cases if 'primary' in r['groups'] or 'without_coverage' in r['groups']]:
            cfg=c['config'];rounds=self.rounds[c['run_id']]
            for threshold in thresholds[cfg['dataset']]:
                crossing=next((r for r in rounds if r['training_examples_cumulative']>=threshold),None)
                method='coverage_fixed_off' if 'without_coverage' in c['groups'] else cfg['method']
                record=dict(dataset=cfg['dataset'],method=method,seed=cfg['seed'],attack=cfg['attack'],
                            threshold=threshold,reached=crossing is not None)
                if crossing is not None:
                    t=crossing['round'];record.update(round=t+1,macro_f1=crossing['macro_f1'],accuracy=crossing['accuracy'],
                        actual_examples=crossing['training_examples_cumulative'],overshoot=crossing['training_examples_cumulative']-threshold,
                        optimizer_minibatches=crossing['optimizer_minibatches_cumulative'],
                        energy_cumulative=float(sum(r['energy'] for r in rounds[:t+1])))
                records.append(record)
        writecsv(self.out/'work_thresholds.csv',records)
        for ds in ['cifar','wisdm','ucihar']:
            for attack in [0.,.1]:
                for threshold in thresholds[ds]:
                    def cell(method):return {r['seed']:r for r in records if r['dataset']==ds and r['attack']==attack and r['threshold']==threshold and r['method']==method and r['reached']}
                    a=cell('coverage')
                    for method in COMPARATORS+['coverage_fixed_off']:
                        b=cell(method);seeds=sorted(set(a)&set(b))
                        record=dict(dataset=ds,attack=attack,threshold=threshold,control=method,coverage_crossings=len(a),control_crossings=len(b),paired_crossings=len(seeds))
                        if seeds:record.update(paired([100*(a[s]['macro_f1']-b[s]['macro_f1']) for s in seeds]))
                        contrasts.append(record)
        writecsv(self.out/'work_threshold_contrasts.csv',contrasts)

    def outputs(self):
        self.inference()
        self.partition_diagnostics()
        self.workload_outputs()
        curves=[];classes=[];aggregates=[];subjects=[]
        for c in self.cases:
            cfg=c["config"]
            if "primary" in c["groups"] or 'without_coverage' in c['groups']:
                b=0;energy=0.
                method='coverage_fixed_off' if 'without_coverage' in c['groups'] else cfg['method']
                for r in self.rounds[c["run_id"]]:
                    b+=r["bytes"];energy+=r['energy']
                    curves.append(dict(dataset=cfg["dataset"],method=method,seed=cfg["seed"],attack=cfg["attack"],
                                       round=r["round"]+1,accuracy=r["accuracy"],macro_f1=r["macro_f1"],bytes_cumulative=b,
                                       joint=int(r["joint"]),energy=r["energy"],energy_cumulative=energy,
                                       training_examples_cumulative=r['training_examples_cumulative'],
                                       optimizer_minibatches_cumulative=r['optimizer_minibatches_cumulative'],
                                       active_endpoints=r['active_endpoints'],predicted_delivery=r['predicted_delivery'],
                                       actual_delivery=r['delivery'],recovery_used=r['admission_recovery'],
                                       **{f'q{q}_updates':r['q_histogram'][i] for i,q in enumerate([1,2,4,8,32])},
                                       control_s=r["control_s"],selected=r["selected"]))
            if 'primary' in c['groups']:
                for index,f1 in enumerate(c["result"]["final_per_class_f1"]):
                    classes.append(dict(dataset=cfg["dataset"],method=cfg["method"],seed=cfg["seed"],attack=cfg["attack"],
                                        class_index=index,f1=f1,recall=c['metrics'][f'class_recall_{index}'],support=np.array(c["result"]["final_confusion"])[index].sum(),
                                        selected_data_support=c["result"]["selected_class_hist"][index],
                                        delivered_data_support=c["result"]["delivered_class_hist"][index],
                                        retained_data_support=c["result"]["retained_class_hist"][index]))
        writecsv(self.out/"learning_curves.csv",curves)
        writecsv(self.out/"per_class_f1.csv",classes)
        factors=[("link_rate","rate"),("drop_rate","drop"),("non_iid","alpha"),("byte_budget","budget"),("energy_budget","energy")]
        for group,field in factors:
            rows=self.select(group)
            keys=sorted({(c["config"]["dataset"],c["config"]["method"],c["config"][field]) for c in rows})
            for ds,method,value in keys:
                cell=[c for c in rows if c["config"]["dataset"]==ds and c["config"]["method"]==method and c["config"][field]==value]
                if len(cell)!=5:raise RuntimeError("Operating regime seed cohort mismatch")
                record=dict(factor=field,dataset=ds,method=method,value=value,n=5)
                for metric in ["final_macro_f1","final_accuracy","joint_compliance","bytes_total","energy_mean","class_coverage"]:
                    d=mean_sd(self.values(cell,metric));record[metric+"_mean"]=d["mean"];record[metric+"_sd"]=d["sd"]
                aggregates.append(record)
        writecsv(self.out/"sensitivity_summary.csv",aggregates)
        for split in range(1,6):
            for method in ["coverage","fedacg_qr","fedcbs_acg_qr","hiflash_qr"]:
                cell=self.select("subject_partitions",split_id=split,method=method)
                if len(cell)!=5:raise RuntimeError("Subject partition cohort mismatch")
                row=dict(split_id=split,method=method,n=5)
                for metric in ["final_macro_f1","final_accuracy","class_coverage","minimum_class_f1","joint_compliance"]:
                    d=mean_sd(self.values(cell,metric));row[metric+"_mean"]=d["mean"];row[metric+"_sd"]=d["sd"]
                subjects.append(row)
        writecsv(self.out/"subject_partition_summary.csv",subjects)
        dump(self.out/"analysis_manifest.json",dict(status="complete",final_runs=len(self.cases),windows=sum(len(r) for r in self.rounds.values()),
             source_sha256=code_hash(),validation_runs=len(json.loads((ROOT/"tuning_manifest.json").read_text())["cases"]),
             analysis_source_sha256={name:sha(ROOT/name) for name in ["cluster_analysis.py","analyze.py","verify_cluster.py"]},
             per_run_sha256=self.hashes,bootstrap_resamples=20000,clean_primary_holm_family=9,attacked_holm_family=9))
        (self.out/"ANALYSIS_COMPLETE").write_text(str(len(self.cases)))
        (self.out/"incomplete_cases.json").unlink(missing_ok=True)
        print("CLUSTER_ANALYSIS_COMPLETE",len(self.cases),flush=True)

if __name__=="__main__":Study().outputs()
