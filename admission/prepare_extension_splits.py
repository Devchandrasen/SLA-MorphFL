"""Prospective training/link seeds and five fixed WISDM subject partitions.

No classifier is fitted or evaluated here. Class coverage is a structural
split requirement. The data audit of the preceding study remains unchanged.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from prepare_data import partition

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"data/prepared"

def dump(path,value):
    path.write_text(json.dumps(value,indent=2),encoding="utf-8")

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def prepare():
    audit=json.loads((OUT/"data_audit.json").read_text())
    reference=json.loads((OUT/"cifar_split_0.json").read_text())
    cy=np.load(OUT/"cifar_y.npy");wy=np.load(OUT/"wisdm_y.npy")
    ws=np.load(OUT/"wisdm_subjects.npy")
    cx=np.load(OUT/"cifar_x.npy",mmap_mode="r")
    wx=np.load(OUT/"wisdm_x.npy",mmap_mode="r")
    validation=np.array(reference["validation"])
    available=np.setdiff1d(np.arange(50000),validation)
    populations={0:audit["wisdm"]["split_subjects"]}
    rng=np.random.default_rng(20261027)
    for split in range(1,6):
        for attempt in range(10000):
            order=rng.permutation(np.unique(ws))
            sets=dict(train=order[:22].tolist(),validation=order[22:29].tolist(),test=order[29:].tolist())
            counts={key:np.bincount(wy[np.isin(ws,subjects)],minlength=6) for key,subjects in sets.items()}
            if all(np.all(c>0) for c in counts.values()) and counts["train"].sum()>=9000:break
        else:raise RuntimeError("No structurally feasible subject partition")
        populations[split]=sets
    files=[]
    for seed in range(40,50):
        for alpha in [.1,.3,1.]:
            suffix="" if alpha==.3 else "_alpha"+str(alpha).replace(".","p")
            for ds,labels,classes,minimum in [("cifar",cy,10,30),("wisdm",wy,6,15)]:
                subject_ids=populations[0]
                pool=available if ds=="cifar" else np.flatnonzero(np.isin(ws,subject_ids["train"]))
                prng=np.random.default_rng(np.random.SeedSequence([91000,seed,0 if ds=="cifar" else 1]))
                shards,moves=partition(pool,labels,classes,prng,minimum,alpha)
                train=[];hold=[];owners=[]
                for client,shard in enumerate(shards):
                    shard=prng.permutation(shard);k=max(10,int(.2*len(shard))) if ds=="cifar" else 0
                    train.append(shard[k:].tolist());hold.extend(shard[:k].tolist());owners.extend([client]*k)
                record=dict(dataset=ds,seed=seed,alpha=alpha,split_id=0,clients=train,client_holdout=hold,
                            holdout_owner=owners,minimum_count_repair_moves=moves)
                if ds=="cifar":
                    tx=cx[np.concatenate(train)]
                    record.update(validation=validation.tolist(),test=list(range(50000,60000)),
                                  mean=(tx.mean((0,2,3),dtype=np.float64)/255).tolist(),
                                  std=(tx.std((0,2,3),dtype=np.float64)/255).tolist())
                    del tx
                else:
                    record.update(validation=np.flatnonzero(np.isin(ws,subject_ids["validation"])).tolist(),
                                  test=np.flatnonzero(np.isin(ws,subject_ids["test"])).tolist(),
                                  **{k:audit["wisdm"][k] for k in ["mean","std"]})
                check_record(record)
                path=OUT/f"{ds}_split_{seed}{suffix}.json";dump(path,record);files.append(path)
        if seed<45:
            for split in range(1,6):
                sets=populations[split]
                ids=np.flatnonzero(np.isin(ws,sets["train"]))
                prng=np.random.default_rng(np.random.SeedSequence([92000,seed,split]))
                shards,moves=partition(ids,wy,6,prng,15,.3)
                tx=wx[ids]
                record=dict(dataset="wisdm",seed=seed,alpha=.3,split_id=split,clients=[s.tolist() for s in shards],
                            client_holdout=[],holdout_owner=[],minimum_count_repair_moves=moves,
                            validation=np.flatnonzero(np.isin(ws,sets["validation"])).tolist(),
                            test=np.flatnonzero(np.isin(ws,sets["test"])).tolist(),
                            mean=tx.mean((0,2),dtype=np.float64).tolist(),std=tx.std((0,2),dtype=np.float64).tolist(),
                            subject_populations=sets)
                check_record(record)
                path=OUT/f"wisdm_split_{seed}_subject{split}.json";dump(path,record);files.append(path)
    dump(OUT/"extension_data_audit.json",dict(protocol_date="2026-10-28",prospective_seeds=list(range(40,50)),
         subject_partitions=populations,selection_uses_predictions=False,
         structural_requirement="all classes in each subject set, at least 9000 training windows",
         split_sha256={p.name:digest(p) for p in files},previous_data_audit_sha256=digest(OUT/"data_audit.json")))
    print("PROSPECTIVE_SPLITS_READY",len(files),flush=True)

def check_record(r):
    groups=[set(np.concatenate(r["clients"])),set(r["client_holdout"]),set(r["validation"]),set(r["test"])]
    assert all(not groups[i]&groups[j] for i in range(4) for j in range(i+1,4))
    assert len(groups[0])==sum(map(len,r["clients"]))
    n=list(map(len,r["clients"]))
    r["training_size_summary"]=dict(min=min(n),max=max(n),total=sum(n),median=float(np.median(n)))

if __name__=="__main__":prepare()
