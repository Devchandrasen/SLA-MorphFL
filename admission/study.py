from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("OMP_NUM_THREADS","4")
from pathlib import Path
from dataclasses import asdict
import argparse
import contextlib
import gc
import gzip
import hashlib
import json
import platform
import sys
import time
import traceback
import numpy as np
import torch
from control import Config,Controller
from learning import Learning
from network import Network
from aggregate import aggregate_group
from adaptive_async import ThresholdAgent
from wire import serialize,deserialize,serialize_many,deserialize_many,distortion_batch,packed_length,WIRE_OVERHEAD

ROOT=Path(__file__).resolve().parent
CODE_FILES=["study.py","learning.py","models.py","control.py","network.py","wire.py","aggregate.py","adaptive_async.py","prepare_data.py","prepare_validation_splits.py","prepare_extension_splits.py","prepare_ucihar.py","sampling.py","matching.py"]

def code_hash():
    h=hashlib.sha256()
    for name in CODE_FILES:h.update(name.encode()+b"\0"+(ROOT/name).read_bytes())
    return h.hexdigest()

def json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(str(type(value)))

def savejson(path,value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,default=json_default,allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def run_id(cfg):
    audit=ROOT/"data"/"prepared"/"data_audit.json"
    data_hash=hashlib.sha256(audit.read_bytes()).hexdigest() if audit.exists() else "unprepared"
    profile=ROOT/"security_profile.json"
    profile_hash=hashlib.sha256(profile.read_bytes()).hexdigest() if profile.exists() else "uncalibrated"
    validation_audit=ROOT/"data"/"prepared"/"validation_data_audit.json"
    validation_hash=hashlib.sha256(validation_audit.read_bytes()).hexdigest() if cfg.validation_only and validation_audit.exists() else None
    suffix="" if cfg.alpha==.3 else "_alpha"+str(cfg.alpha).replace(".","p")
    if cfg.split_id:suffix+="_subject"+str(cfg.split_id)
    split=ROOT/"data/prepared"/f"{cfg.dataset}_split_{cfg.seed}{suffix}.json"
    split_hash=hashlib.sha256(split.read_bytes()).hexdigest() if split.exists() else "missing"
    return hashlib.sha256(json.dumps({"config":asdict(cfg),"split":split_hash,"code":code_hash(),"data":data_hash,"security":profile_hash,
                                     "validation":validation_hash},sort_keys=True).encode()).hexdigest()[:20]

def run(cfg,out=None,pilot=False):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    rid=run_id(cfg);out=Path(out) if out else ROOT/"results"/rid
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    learn=Learning(cfg.dataset,cfg.seed,"cuda",cfg.alpha,cfg.batch_clients,cfg.lr,cfg=cfg)
    initial_hash=hashlib.sha256(learn.initial.cpu().numpy().tobytes()).hexdigest()
    model=learn.initial.clone()
    server_velocity=torch.zeros_like(model)
    # The emulator stores inactive client state in host RAM. All residual
    # arithmetic still executes in float32 on the GPU; transfers preserve bits.
    residual=torch.zeros((600,learn.layout.size),device="cpu") if cfg.ef else None
    controller=Controller(cfg,learn)
    net=Network(cfg,rid)
    malicious=np.zeros(600,dtype=bool)
    malicious[np.random.default_rng(62000+cfg.seed).permutation(600)[:round(600*cfg.attack)]]=True
    versions=np.zeros(6,np.int64);cloud_version=0
    edge_models=model[None,:].repeat(6,1) if cfg.asynchronous else None
    agent=ThresholdAgent(cfg.seed) if cfg.asynchronous else None
    previous_val=0.;previous_delivery=0.;previous_bytes=0.
    rounds=[];selections=np.zeros(600,np.int64);delivered_counts=np.zeros(600,np.int64)
    train_samples=0;optimizer_steps=0;total_time=0.;target=.65 if cfg.dataset=="cifar" else .85
    reached=None;honest_delivered=0;honest_rejected=0;bad_delivered=0;bad_retained=0
    async_stale_rejected=0;krum_fallbacks=0
    meta={"run_id":rid,"config":asdict(cfg),"code_sha256":code_hash(),
          "initial_model_sha256":initial_hash,"python":sys.version,"torch":torch.__version__,
          "cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),"platform":platform.platform(),
          "pilot":pilot or cfg.validation_only,"evaluation_subset":"validation" if cfg.validation_only else "test",
          "tf32":True,"optimizer_state":"reset_each_participation",
          "source_of_learning":"executed_local_SGD_and_checkpoint_evaluation"}
    meta["residual_storage"]="host_float32_with_GPU_arithmetic"
    savejson(out/"provenance.json",meta)
    torch.save({"vector":model.cpu(),"layout":list(zip(learn.layout.names,learn.layout.shapes))},out/"initial.pt")
    evaluated_version=None;evaluation_count=0
    with gzip.open(out/"events.jsonl.gz","wt",encoding="utf-8") as eventlog, open(out/"rounds.jsonl","w",encoding="utf-8") as roundlog:
        for t in range(cfg.rounds):
            tick=time.perf_counter()
            trace=net.trace(t)
            epochs=np.random.default_rng(np.random.SeedSequence([cfg.seed,t,33417])).integers(1,4,600)
            thresholds=np.full(6,5);states=[]
            if cfg.asynchronous:
                for e in range(6):
                    state=np.array([t/120,previous_val,(cloud_version-versions[e])/6,
                                    previous_delivery,previous_bytes/cfg.budget,
                                    trace["available"].mean(),trace["rates"][:,2*e:2*e+2].mean()/(cfg.rate*1e6),
                                    controller.q[0]/(1+controller.q[0])],np.float32)
                    states.append(state);thresholds[e]=agent.choose(state)
                    if cloud_version-versions[e]>thresholds[e]:
                        edge_models[e]=model;versions[e]=cloud_version
            # Telemetry reports the coordinator version; data messages carry their
            # actual base version, possibly an older edge version for HiFL.
            observed_bytes=net.telemetry(trace,controller,epochs,t,np.full(600,cloud_version,np.int64))
            c0=time.perf_counter()
            action,predicted_control=controller.choose(trace,epochs,t)
            control_time=time.perf_counter()-c0
            if observed_bytes!=predicted_control:raise AssertionError("Control-byte ledger mismatch")
            events=[];latencies=[];utilities=np.array([]);distortions=np.empty((0,4));aggtime=0.;traintime=0.
            update_bytes=0;energy=0.;accepted=[];fallbacks=0
            group_count=0;edge_count=0;switches=0;examples_now=0;steps_now=0
            selected_hist=np.zeros(learn.classes,dtype=np.int64)
            delivered_hist=np.zeros(learn.classes,dtype=np.int64)
            retained_hist=np.zeros(learn.classes,dtype=np.int64)
            if action is not None:
                ids=action["ids"];selections[ids]+=1
                selected_hist=learn.hist[ids].sum(0)
                switches=int(np.sum((controller.last_assignment[ids]>=0)&(controller.last_assignment[ids]!=action["assign"])))
                if cfg.asynchronous:
                    edge_for=action["assign"]//2
                    base=edge_models[torch.as_tensor(edge_for,device="cuda")]
                    base_versions=versions[edge_for].copy()
                else:
                    sending=model+cfg.server_momentum*server_velocity if cfg.loss_name=="fedacg" else model
                    base=sending[None,:].repeat(len(ids),1);base_versions=np.full(len(ids),cloud_version,np.int64)
                updates,utilities,traintime=learn.train(ids,base,t,epochs[ids],malicious)
                steps_now=int(np.sum(epochs[ids]*np.ceil(learn.n[ids]/64)))
                examples_now=int(np.sum(epochs[ids]*learn.n[ids]))
                optimizer_steps+=steps_now;train_samples+=examples_now
                inputs=updates+(residual[ids].to("cuda") if residual is not None else 0)
                if not torch.isfinite(inputs).all():raise FloatingPointError("Nonfinite compression input")
                distortions=distortion_batch(inputs,learn.layout).cpu().numpy() if cfg.compressed else np.zeros((len(ids),4))
                messages=[]
                bodies=serialize_many(inputs,learn.layout,np.array([1,2,4,8,32])[action["qids"]])
                for z,(i,body) in enumerate(zip(ids,bodies)):
                    messages.append(net.channel.seal(body,int(i),t,int(base_versions[z])))
                del bodies
                train_energy=cfg.training_energy(learn.n[ids],epochs[ids])
                received,events,latencies=net.deliver(action,messages,trace,t,train_energy,base_versions)
                update_bytes=sum(e["emitted_bytes"] for e in events)
                energy=sum(e["energy"] for e in events)
                received_vectors={}
                if received:
                    positions=sorted(received)
                    decoded=deserialize_many([received[z] for z in positions],learn.layout,"cuda")
                    for k,z in enumerate(positions):
                        vector=decoded[k];received_vectors[z]=vector
                        delivered_counts[ids[z]]+=1
                        delivered_hist+=learn.hist[ids[z]]
                        if residual is not None:inputs[z]-=vector
                        events[z]["payload_sha256"]=hashlib.sha256(received[z]).hexdigest()
                if residual is not None:residual[ids]=inputs.cpu()
                if cfg.compressed and observed_bytes+update_bytes>cfg.budget:
                    raise AssertionError("Hard client-byte cap violated")
                a0=time.perf_counter();group_updates=[]
                for j in sorted(set(action["assign"])):
                    row=[z for z in received_vectors if action["assign"][z]==j]
                    if not row:continue
                    vectors=torch.stack([received_vectors[z] for z in row])
                    kind="proposed" if cfg.robust else "mean"
                    if cfg.aggregation_rule:kind=cfg.aggregation_rule
                    delta,mass,keep,fallback=aggregate_group(vectors,ids[row],learn.n,kind,cfg.trim)
                    fallbacks+=int(fallback)
                    group_updates.append((int(j),delta,mass))
                    accepted.extend(keep)
                if accepted:retained_hist=learn.hist[np.array(accepted,dtype=int)].sum(0)
                torch.cuda.synchronize();aggtime=time.perf_counter()-a0
                group_count=len(group_updates);edge_count=len({z[0]//2 for z in group_updates})
                previous_model=model.clone()
                if not cfg.asynchronous:
                    if group_updates:
                        mass=sum(z[2] for z in group_updates)
                        combined=sum(z[1]*z[2] for z in group_updates)/mass
                        if cfg.loss_name=="fedacg":
                            server_velocity=cfg.server_momentum*server_velocity+combined
                            model=model+server_velocity
                        else:model=model+combined
                        cloud_version+=1
                else:
                    edges=[]
                    for e in range(6):
                        groups=[z for z in group_updates if z[0]//2==e]
                        if not groups:continue
                        mass=sum(z[2] for z in groups)
                        value=edge_models[e]+sum(z[1]*z[2] for z in groups)/mass
                        edges.append((cfg.deadline+aggtime/6+trace["backhaul"][e],e,value))
                    for _,e,value in sorted(edges,key=lambda x:(x[0],x[1])):
                        stale=cloud_version-versions[e]
                        if stale<=thresholds[e]:
                            mix=.9/(1+stale)
                            model=(1-mix)*model+mix*value;cloud_version+=1
                        else:async_stale_rejected+=1
                        # Local edge model retains its aggregate, until checked in.
                        edge_models[e]=value
                if not torch.isfinite(model).all():raise FloatingPointError("Nonfinite coordinator model")
                for z,event in enumerate(events):
                    event["malicious"]=bool(malicious[ids[z]])
                    event["filter_retained"]=int(ids[z]) in accepted
                    if event["delivered"]:
                        if event["malicious"]:
                            bad_delivered+=1;bad_retained+=int(event["filter_retained"])
                        else:
                            honest_delivered+=1;honest_rejected+=int(not event["filter_retained"])
                    eventlog.write(json.dumps(event,default=json_default)+"\n")
                del messages,inputs,updates,base,received_vectors,group_updates,previous_model
            U=len(latencies)/len(action["ids"]) if action is not None else 0.
            B=observed_bytes+update_bytes
            selected=len(action["ids"]) if action is not None else 0
            metrics={"round":t,"delivery":U,"bytes":B,"energy":energy,
                     "selected":selected,"delivered":len(latencies),
                     "joint":bool(selected>=cfg.kmin and U>=.9 and B<=cfg.budget and energy<=cfg.energy),
                     "byte_violation":B>cfg.budget,"energy_violation":energy>cfg.energy,
                     "latency_p95_s":float(np.quantile(latencies,.95)) if latencies else None,
                     "control_bytes":observed_bytes,"update_bytes":update_bytes,
                     "control_s":control_time,"local_training_s":traintime,"aggregation_s":aggtime,
                     "cloud_version":cloud_version,"krum_fallbacks":fallbacks,
                     "training_examples":examples_now,"training_examples_cumulative":train_samples,
                     "optimizer_minibatches":steps_now,"optimizer_minibatches_cumulative":optimizer_steps,
                     "topology_switches":switches,"active_endpoints":len(set(action["assign"])) if action is not None else 0,
                     "predicted_delivery":action.get("predicted_delivery") if action is not None else None,
                     "admission_recovery":bool(action.get('recovery_used',False)) if action is not None else False,
                     "energy_completion":bool(action.get('energy_completion_used',False)) if action is not None else False,
                     "completion_onebit_energy":action.get('completion_onebit_energy') if action is not None else None,
                     "predicted_energy":action.get('predicted_energy') if action is not None else None,
                     "reserved_bytes":action.get("reserved_bytes") if action is not None else None,
                     "downlink_modeled_bytes":selected*(packed_length(learn.layout,32)+28)+len(latencies)*32,
                     "backhaul_modeled_bytes":(group_count+edge_count)*(packed_length(learn.layout,32)+28+8),
                     "q_histogram":np.bincount(action["qids"],minlength=5).tolist() if action is not None else [0]*5}
            metrics["selected_class_hist"]=selected_hist.tolist()
            metrics["admission_diagnostics"]=controller.last_decision.copy()
            metrics["delivered_class_hist"]=delivered_hist.tolist()
            metrics["retained_class_hist"]=retained_hist.tolist()
            metrics["total_network_accounted_bytes"]=B+metrics["downlink_modeled_bytes"]+metrics["backhaul_modeled_bytes"]
            if any(v>cfg.deadline+1e-10 for v in latencies):raise AssertionError("Censored latency exceeds deadline")
            controller.update(action,metrics,utilities,distortions,t,events)
            metrics["queues"]=controller.q.tolist()
            if not pilot:
                if evaluated_version!=cloud_version:
                    ev=learn.evaluate(model,"validation" if cfg.validation_only else "test")
                    evaluated_version=cloud_version;evaluation_count+=1
                metrics.update({"accuracy":ev["accuracy"],"macro_f1":ev["macro_f1"],"test_loss":ev["loss"]})
                if reached is None and ev["accuracy"]>=target:
                    reached={"round":t+1,"bytes":int(sum(r["bytes"] for r in rounds)+B)}
                if cfg.asynchronous:
                    val=ev if cfg.validation_only else learn.evaluate(model,"validation")
                    reward=100*(val["accuracy"]-previous_val)-.1*B/cfg.budget-.1*(1-U)
                    for e in range(6):
                        new=states[e].copy();new[0]=(t+1)/120;new[1]=val["accuracy"]
                        new[2]=(cloud_version-versions[e])/6;new[3]=U;new[4]=B/cfg.budget
                        agent.observe(states[e],int(thresholds[e]),float(reward),new)
                    previous_val=val["accuracy"]
            previous_delivery=U;previous_bytes=B
            metrics["execution_s"]=time.perf_counter()-tick;total_time+=metrics["execution_s"]
            rounds.append(metrics);krum_fallbacks+=fallbacks
            roundlog.write(json.dumps(metrics,default=json_default,allow_nan=False)+"\n");roundlog.flush()
            if (t+1)%30==0 or t==cfg.rounds-1:
                torch.save({"vector":model.cpu(),"round":t+1,"config":asdict(cfg),
                            "test":None if pilot or cfg.validation_only else ev,
                            "validation":ev if cfg.validation_only and not pilot else None},out/f"checkpoint_{t+1:03}.pt")
            if pilot or (t+1)%20==0:
                print(json.dumps({"run":rid,"dataset":cfg.dataset,"method":cfg.method,"round":t+1,
                                  "round_s":metrics["execution_s"],"selected":selected,
                                  "accuracy":metrics.get("accuracy")}),flush=True)
    fairness=None if pilot or cfg.validation_only else learn.final_fairness(model)
    selection_jain=float(selections.sum()**2/(600*np.sum(selections**2))) if np.any(selections) else None
    summary={"run_id":rid,"config":asdict(cfg),"code_sha256":code_hash(),"pilot":pilot or cfg.validation_only,
             "evaluation_subset":"validation" if cfg.validation_only else "test",
             "rounds":cfg.rounds,"final_accuracy":None if pilot else rounds[-1]["accuracy"],
             "final_macro_f1":None if pilot else rounds[-1]["macro_f1"],
             "joint_compliance":float(np.mean([r["joint"] for r in rounds])),
             "delivery_mean":float(np.mean([r["delivery"] for r in rounds])),
             "bytes_total":int(sum(r["bytes"] for r in rounds)),"energy_total":float(sum(r["energy"] for r in rounds)),
             "byte_violation_rate":float(np.mean([r["byte_violation"] for r in rounds])),
             "energy_violation_rate":float(np.mean([r["energy_violation"] for r in rounds])),
             "target":target,"target_reached":reached,"fairness":fairness,"selection_jain":selection_jain,
             "selections":selections.tolist(),"delivered_counts":delivered_counts.tolist(),
             "honest_rejection":honest_rejected/honest_delivered if honest_delivered else None,
             "malicious_acceptance":bad_retained/bad_delivered if bad_delivered else None,
             "honest_delivered":honest_delivered,"malicious_delivered":bad_delivered,
             "krum_fallbacks":krum_fallbacks,"async_stale_edge_rejections":async_stale_rejected,
             "processed_training_examples":train_samples,"optimizer_minibatches":optimizer_steps,
             "execution_s":total_time,"elapsed_s":time.perf_counter()-start,
             "final_per_class_f1":None if pilot else ev["per_class_f1"],
             "final_confusion":None if pilot else ev["confusion"],
             "class_coverage":None if pilot else float(np.mean(np.array(ev["per_class_f1"])>0)),
             "minimum_class_f1":None if pilot else float(np.min(ev["per_class_f1"])),
             "selected_class_hist":np.sum([r["selected_class_hist"] for r in rounds],axis=0).tolist(),
             "delivered_class_hist":np.sum([r["delivered_class_hist"] for r in rounds],axis=0).tolist(),
             "retained_class_hist":np.sum([r["retained_class_hist"] for r in rounds],axis=0).tolist(),
             "training_class_weights":learn.class_weights.cpu().tolist()}
    summary["distinct_test_checkpoint_evaluations"]=evaluation_count if not pilot and not cfg.validation_only else 0
    summary["distinct_validation_checkpoints"]=evaluation_count if not pilot and (cfg.validation_only or cfg.asynchronous) else 0
    summary["validation_evaluation_calls"]=(evaluation_count if cfg.validation_only else cfg.rounds if cfg.asynchronous else 0) if not pilot else 0
    summary["gpu_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
    summary["downlink_modeled_bytes"]=sum(r["downlink_modeled_bytes"] for r in rounds)
    summary["backhaul_modeled_bytes"]=sum(r["backhaul_modeled_bytes"] for r in rounds)
    summary["topology_switches"]=sum(r["topology_switches"] for r in rounds)
    savejson(out/"result.json",summary)
    (out/"DONE").write_text(rid,encoding="ascii")
    print(json.dumps({"completed":rid,"elapsed_s":summary["elapsed_s"]}),flush=True)
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--case",type=Path);p.add_argument("--pilot",action="store_true")
    p.add_argument("--dataset",default="cifar");p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    cfg=Config(**json.loads(args.case.read_text())["config"]) if args.case else Config(dataset=args.dataset,rounds=args.rounds)
    run(cfg,args.out,pilot=args.pilot)
