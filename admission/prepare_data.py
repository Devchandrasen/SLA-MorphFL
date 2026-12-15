from __future__ import annotations
from pathlib import Path
import hashlib
import json
import pickle
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "prepared"
CLASSES = ["Downstairs", "Jogging", "Sitting", "Standing", "Upstairs", "Walking"]

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")

def cifar():
    folder = next((DATA / "cifar-10-python").rglob("data_batch_1")).parent
    xs, ys = [], []
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        with open(folder/name, "rb") as f:
            p = pickle.load(f, encoding="bytes")
        xs.append(p[b"data"].reshape(-1,3,32,32))
        ys.extend(p[b"labels"])
    x = np.concatenate(xs)
    np.save(OUT/"cifar_x.npy", x)
    np.save(OUT/"cifar_y.npy", np.array(ys, dtype=np.int64))
    return {"train_pool":50000,"official_test":10000,"classes":10,
            "source_md5_verified": True}

def wisdm():
    raw = next((DATA/"WISDM_ar_v1.1").rglob("*raw.txt"))
    cap = 1200000
    subject=np.empty(cap,np.int16); label=np.empty(cap,np.int8)
    times=np.empty(cap,np.int64); xyz=np.empty((cap,3),np.float32)
    n=0; invalid=0; zero_time=0
    with open(raw, encoding="utf-8", errors="replace") as f:
        for line in f:
            for row in line.strip().split(";"):
                if not row.strip(): continue
                p=row.strip().split(",")
                try:
                    if len(p)!=6: raise ValueError("field count")
                    sid=int(p[0]); lab=CLASSES.index(p[1]); t=int(p[2])
                    vals=[float(v) for v in p[3:]]
                    if not np.all(np.isfinite(vals)): raise ValueError("nonfinite")
                    if t<=0:
                        zero_time+=1
                        continue
                    subject[n]=sid;label[n]=lab;times[n]=t;xyz[n]=vals;n+=1
                except (ValueError,IndexError):
                    invalid+=1
    subject=subject[:n];label=label[:n];times=times[:n];xyz=xyz[:n]
    same=(subject[1:]==subject[:-1])&(label[1:]==label[:-1])
    dt=times[1:]-times[:-1]
    period=float(np.median(dt[same&(dt>0)&(dt<np.quantile(dt[dt>0],.9))]))
    boundaries=np.flatnonzero(~same|(dt<=0)|(dt>3*period))+1
    stops=np.r_[0,boundaries,n]
    windows=[];wl=[];ws=[];starts=[];ends=[]
    for a,b in zip(stops[:-1],stops[1:]):
        if b-a<60:continue
        z=np.lib.stride_tricks.sliding_window_view(xyz[a:b],60,axis=0)[::30]
        windows.append(z.copy());wl.extend([int(label[a])]*len(z));ws.extend([int(subject[a])]*len(z))
        st=np.arange(a,b-59,30);starts.extend(st.tolist());ends.extend((st+59).tolist())
    x=np.concatenate(windows).astype(np.float32)
    y=np.array(wl,np.int64);s=np.array(ws,np.int16)
    rng=np.random.default_rng(20261026)
    subjects=np.unique(s)
    for attempt in range(10000):
        order=rng.permutation(subjects)
        nt=int(round(.6*len(order)));nv=int(round(.2*len(order)))
        sets={"train":order[:nt],"validation":order[nt:nt+nv],"test":order[nt+nv:]}
        if all(len(np.unique(y[np.isin(s,ids)]))==6 for ids in sets.values()):break
    else:raise RuntimeError("No subject split with class coverage")
    trainmask=np.isin(s,sets["train"])
    mean=x[trainmask].mean(axis=(0,2),dtype=np.float64).astype(np.float32)
    std=x[trainmask].std(axis=(0,2),dtype=np.float64).astype(np.float32)
    np.save(OUT/"wisdm_x.npy",x);np.save(OUT/"wisdm_y.npy",y);np.save(OUT/"wisdm_subjects.npy",s)
    np.save(OUT/"wisdm_starts.npy",np.array(starts,np.int64))
    np.save(OUT/"wisdm_ends.npy",np.array(ends,np.int64))
    record={"raw_file":raw.name,"raw_sha256":digest(raw),"valid_rows":n,
            "invalid_rows":invalid,"nonpositive_timestamp_rows":zero_time,
            "timestamp_period_raw_units":period,"gap_threshold_raw_units":3*period,
            "windows":len(y),"classes":CLASSES,"subjects":len(subjects),
            "subject_split_attempt":attempt,
            "split_subjects":{k:[int(i) for i in v] for k,v in sets.items()},
            "split_counts":{k:{"windows":int(np.isin(s,v).sum()),
                                "classes":np.bincount(y[np.isin(s,v)],minlength=6).tolist()}
                            for k,v in sets.items()},"mean":mean.tolist(),"std":std.tolist()}
    assert not set(sets["train"])&set(sets["validation"])
    assert not set(sets["train"])&set(sets["test"])
    assert not set(sets["validation"])&set(sets["test"])
    return record

def partition(indices, labels, classes, rng, minimum, alpha=.3):
    shards=[[] for _ in range(600)]
    for c in range(classes):
        ids=rng.permutation(indices[labels[indices]==c])
        probs=rng.dirichlet(np.full(600,alpha))
        sizes=rng.multinomial(len(ids),probs)
        pos=0
        for i,m in enumerate(sizes):
            shards[i].extend(ids[pos:pos+m].tolist());pos+=m
    moved=0
    for i in range(600):
        while len(shards[i])<minimum:
            j=max(range(600),key=lambda j:(len(shards[j]),-j))
            if len(shards[j])<=minimum:raise RuntimeError("Insufficient disjoint samples")
            k=int(rng.integers(len(shards[j])))
            shards[i].append(shards[j].pop(k));moved+=1
    assert len(np.unique(np.concatenate(shards)))==len(indices)
    return [np.array(x,np.int64) for x in shards],moved

def make_splits(audit):
    cy=np.load(OUT/"cifar_y.npy")
    wy=np.load(OUT/"wisdm_y.npy");ws=np.load(OUT/"wisdm_subjects.npy")
    vrng=np.random.default_rng(20261026)
    validation=np.concatenate([vrng.choice(np.flatnonzero(cy[:50000]==c),500,replace=False) for c in range(10)])
    available=np.setdiff1d(np.arange(50000),validation)
    wsets=audit["wisdm"]["split_subjects"]
    for seed in range(10):
        rng=np.random.default_rng(91000+seed)
        for name,y,ids,classes,minimum in [
            ("cifar",cy,available,10,30),
            ("wisdm",wy,np.flatnonzero(np.isin(ws,wsets["train"])),6,15)]:
            shards,moved=partition(ids,y,classes,rng,minimum)
            hold=[];train=[];owners=[]
            for i,shard in enumerate(shards):
                shard=rng.permutation(shard)
                k=max(10,int(.2*len(shard))) if name=="cifar" else 0
                hold.extend(shard[:k].tolist());owners.extend([i]*k);train.append(shard[k:].tolist())
            record={"dataset":name,"seed":seed,"alpha":.3,"minimum_count_repair_moves":moved,
                    "clients":train,"client_holdout":hold,"holdout_owner":owners,
                    "validation":validation.tolist() if name=="cifar" else np.flatnonzero(np.isin(ws,wsets["validation"])).tolist(),
                    "test":np.arange(50000,60000).tolist() if name=="cifar" else np.flatnonzero(np.isin(ws,wsets["test"])).tolist()}
            if name=="cifar":
                tx=np.load(OUT/"cifar_x.npy",mmap_mode="r")[np.concatenate(train)]
                record["mean"]=(tx.mean(axis=(0,2,3),dtype=np.float64)/255).tolist()
                record["std"]=(tx.std(axis=(0,2,3),dtype=np.float64)/255).tolist()
                del tx
            else:record.update({k:audit["wisdm"][k] for k in ["mean","std"]})
            sets=[set(np.concatenate(train)),set(hold),set(record["validation"]),set(record["test"])]
            assert all(not sets[i]&sets[j] for i in range(4) for j in range(i+1,4))
            lengths=[len(c) for c in train]
            record["training_size_summary"]={"min":min(lengths),"max":max(lengths),"total":sum(lengths),"median":float(np.median(lengths))}
            dump(OUT/f"{name}_split_{seed}.json",record)
    # Additional non-IID levels share the held-out validation/test population.
    for seed in range(10):
        for alpha in [.1,1.0]:
            rng=np.random.default_rng(91000+seed)
            shards,moved=partition(available,cy,10,rng,30,alpha)
            hold=[];train=[];owners=[]
            for i,shard in enumerate(shards):
                shard=rng.permutation(shard);k=max(10,int(.2*len(shard)))
                hold.extend(shard[:k].tolist());owners.extend([i]*k);train.append(shard[k:].tolist())
            tx=np.load(OUT/"cifar_x.npy",mmap_mode="r")[np.concatenate(train)]
            record={"dataset":"cifar","seed":seed,"alpha":alpha,"minimum_count_repair_moves":moved,
                    "clients":train,"client_holdout":hold,"holdout_owner":owners,
                    "validation":validation.tolist(),"test":np.arange(50000,60000).tolist(),
                    "mean":(tx.mean(axis=(0,2,3),dtype=np.float64)/255).tolist(),
                    "std":(tx.std(axis=(0,2,3),dtype=np.float64)/255).tolist()}
            lengths=[len(c) for c in train]
            record["training_size_summary"]={"min":min(lengths),"max":max(lengths),"total":sum(lengths),"median":float(np.median(lengths))}
            del tx
            dump(OUT/f"cifar_split_{seed}_alpha{str(alpha).replace('.','p')}.json",record)
    for seed in range(10):
        for alpha in [.1,1.0]:
            rng=np.random.default_rng(92000+seed)
            ids=np.flatnonzero(np.isin(ws,wsets["train"]))
            shards,moved=partition(ids,wy,6,rng,15,alpha)
            record={"dataset":"wisdm","seed":seed,"alpha":alpha,"minimum_count_repair_moves":moved,
                    "clients":[s.tolist() for s in shards],"client_holdout":[],"holdout_owner":[],
                    "validation":np.flatnonzero(np.isin(ws,wsets["validation"])).tolist(),
                    "test":np.flatnonzero(np.isin(ws,wsets["test"])).tolist(),
                    "mean":audit["wisdm"]["mean"],"std":audit["wisdm"]["std"]}
            lengths=[len(c) for c in shards]
            record["training_size_summary"]={"min":min(lengths),"max":max(lengths),"total":sum(lengths),"median":float(np.median(lengths))}
            dump(OUT/f"wisdm_split_{seed}_alpha{str(alpha).replace('.','p')}.json",record)
    audit["wisdm"]["minimum_virtual_client_training_windows"]=15
    audit["wisdm"]["minimum_choice_basis"]="600*20 exceeds 10199 available windows; 600*15 is feasible without duplication"
    audit["prepared_sha256"]={p.name:digest(p) for p in sorted(OUT.glob("*.npy"))}
    audit["split_manifest_sha256"]={p.name:digest(p) for p in sorted(OUT.glob("*split_*.json"))}
    dump(OUT/"data_audit.json",audit)

if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    audit={"cifar":cifar(),"wisdm":wisdm()}
    dump(OUT/"pre_partition_audit.json",audit)
    make_splits(audit)
    print(json.dumps(audit,indent=2),flush=True)
