"""Additional tuning seeds; primary splits and their audit stay byte-identical."""
import json
import numpy as np
from prepare_data import OUT,partition,dump,digest

audit=json.loads((OUT/"data_audit.json").read_text())
reference=json.loads((OUT/"cifar_split_0.json").read_text())
cy=np.load(OUT/"cifar_y.npy");wy=np.load(OUT/"wisdm_y.npy")
ws=np.load(OUT/"wisdm_subjects.npy")
validation=np.array(reference["validation"])
available=np.setdiff1d(np.arange(50000),validation)
files=[]
for seed in [24,25]:
    rng=np.random.default_rng(91000+seed)
    for name,y,ids,classes,minimum in [
        ("cifar",cy,available,10,30),
        ("wisdm",wy,np.flatnonzero(np.isin(ws,audit["wisdm"]["split_subjects"]["train"])),6,15)]:
        shards,moved=partition(ids,y,classes,rng,minimum)
        hold=[];train=[];owners=[]
        for i,shard in enumerate(shards):
            shard=rng.permutation(shard);k=max(10,int(.2*len(shard))) if name=="cifar" else 0
            hold.extend(shard[:k].tolist());owners.extend([i]*k);train.append(shard[k:].tolist())
        record={"dataset":name,"seed":seed,"alpha":.3,"minimum_count_repair_moves":moved,
                "clients":train,"client_holdout":hold,"holdout_owner":owners,
                "validation":validation.tolist() if name=="cifar" else np.flatnonzero(np.isin(ws,audit["wisdm"]["split_subjects"]["validation"])).tolist(),
                "test":np.arange(50000,60000).tolist() if name=="cifar" else np.flatnonzero(np.isin(ws,audit["wisdm"]["split_subjects"]["test"])).tolist()}
        if name=="cifar":
            x=np.load(OUT/"cifar_x.npy",mmap_mode="r")[np.concatenate(train)]
            record["mean"]=(x.mean(axis=(0,2,3),dtype=np.float64)/255).tolist()
            record["std"]=(x.std(axis=(0,2,3),dtype=np.float64)/255).tolist()
            del x
        else:record.update({k:audit["wisdm"][k] for k in ["mean","std"]})
        assert len(np.unique(np.concatenate(train)))==sum(map(len,train))
        assert not set(np.concatenate(train))&set(record["validation"])
        lengths=list(map(len,train))
        record["training_size_summary"]={"min":min(lengths),"max":max(lengths),"total":sum(lengths),"median":float(np.median(lengths))}
        path=OUT/f"{name}_split_{seed}.json";dump(path,record);files.append(path)
dump(OUT/"validation_data_audit.json",{"seeds":[24,25],"primary_data_audit_sha256":digest(OUT/"data_audit.json"),
     "split_sha256":{p.name:digest(p) for p in files},"test_samples_evaluated":False})
print("VALIDATION_SPLITS_READY",flush=True)
