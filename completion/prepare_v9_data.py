"""Make new training seed blocks on the unchanged, explicitly reused populations."""
from pathlib import Path
import json,hashlib
import numpy as np
from prepare_data import partition

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'data/prepared';OLD=ROOT.parent/'data/prepared'
SEEDS=[26,27]+list(range(60,70))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def prepare():
    files={};roles={}
    for ds,classes,minimum in [('cifar',10,30),('wisdm',6,15),('ucihar',6,5)]:
        reference=json.loads((OLD/(ds+'_split_40.json')).read_text())
        labels=np.load(OUT/(ds+'_y.npy'))
        pool=np.concatenate(reference['clients'])
        if ds=='cifar':pool=np.r_[pool,np.array(reference['client_holdout'],dtype=int)]
        pool=np.sort(pool)
        roles[ds]={key:sha(OLD/(ds+'_split_40.json')) for key in ['source_split_sha256']}
        roles[ds].update(training_pool=len(pool),validation_count=len(reference['validation']),test_count=len(reference['test']),
                         population_is_new=False)
        for seed in SEEDS:
            rng=np.random.default_rng(np.random.SeedSequence([20261103,seed,classes,0 if ds=='cifar' else 1 if ds=='wisdm' else 2]))
            shards,moves=partition(pool,labels,classes,rng,minimum,.3)
            train=[];hold=[];owners=[]
            for i,shard in enumerate(shards):
                shard=rng.permutation(shard);k=max(10,int(.2*len(shard))) if ds=='cifar' else 0
                train.append(shard[k:].tolist());hold.extend(shard[:k].tolist());owners.extend([i]*k)
            record=dict(dataset=ds,seed=seed,alpha=.3,split_id=0,clients=train,client_holdout=hold,
                        holdout_owner=owners,minimum_count_repair_moves=moves,
                        validation=reference['validation'],test=reference['test'])
            x=np.load(OUT/(ds+'_x.npy'),mmap_mode='r')[np.concatenate(train)]
            axes=(0,2,3) if ds=='cifar' else (0,2)
            scale=255. if ds=='cifar' else 1.
            record.update(mean=(x.mean(axes,dtype=np.float64)/scale).tolist(),
                          std=(x.std(axes,dtype=np.float64)/scale).tolist())
            del x
            groups=[set(np.concatenate(train)),set(hold),set(reference['validation']),set(reference['test'])]
            assert all(not groups[i]&groups[j] for i in range(4) for j in range(i+1,4))
            assert len(groups[0])==sum(map(len,train))
            counts=np.stack([np.bincount(labels[a],minlength=classes) for a in train])
            assert np.all(counts.sum(0)>0)
            record['training_size_summary']=dict(min=min(map(len,train)),max=max(map(len,train)),
                total=sum(map(len,train)),median=float(np.median(list(map(len,train)))))
            path=OUT/f'{ds}_split_{seed}.json'
            assert not path.exists(),'Do not overwrite a frozen split'
            path.write_text(json.dumps(record,indent=2)+'\n');files[path.name]=sha(path)
    audit=dict(protocol_date='2026-11-03',validation_seeds=[26,27],final_seeds=list(range(60,70)),
               new_test_population=False,roles=roles,split_sha256=files,
               explanation='New training partitions and stochastic seeds. The already evaluated subject and image test populations are reused, so this is not independent population validation.')
    (OUT/'v9_data_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('V9_DATA_PREPARED',len(files),flush=True)

if __name__=='__main__':prepare()
