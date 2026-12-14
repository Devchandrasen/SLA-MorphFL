"""Independent UCI HAR benchmark with the official held-out test subjects.

Only total-acceleration x/y/z inertial channels are used. The official
128-sample windows remain intact. Five official training subjects form a
validation population. No model is evaluated by this preparation script.
"""
from pathlib import Path
from io import BytesIO,StringIO
import hashlib,json,zipfile
import numpy as np
import requests
from prepare_data import partition

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/prepared'
URL='https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')

def prepare():
    raw=ROOT/'data/uci_har_official.zip'
    if not raw.exists():
        response=requests.get(URL,timeout=(30,180));response.raise_for_status()
        raw.write_bytes(response.content)
    archive=zipfile.ZipFile(raw)
    if not any(n.endswith('/train/y_train.txt') for n in archive.namelist()):
        nested=[n for n in archive.namelist() if n.endswith('UCI HAR Dataset.zip')]
        if len(nested)!=1:raise RuntimeError('Unexpected official UCI archive structure')
        archive=zipfile.ZipFile(BytesIO(archive.read(nested[0])))
    prefix=next(n[:-len('train/y_train.txt')] for n in archive.namelist() if n.endswith('/train/y_train.txt'))
    def array(name,dtype=float):return np.loadtxt(StringIO(archive.read(prefix+name).decode()),dtype=dtype)
    xs=[];ys=[];ss=[]
    for role in ['train','test']:
        xs.append(np.stack([array(role+'/Inertial Signals/total_acc_'+c+'_'+role+'.txt',np.float32) for c in 'xyz'],axis=1))
        ys.append(array(role+'/y_'+role+'.txt',int)-1)
        ss.append(array(role+'/subject_'+role+'.txt',int))
    x=np.concatenate(xs).astype(np.float32);y=np.concatenate(ys).astype(np.int8)
    subjects=np.concatenate(ss).astype(np.int16)
    assert len(y)==10299 and x.shape==(10299,3,128) and np.isfinite(x).all()
    official_training=np.unique(ss[0]);official_test=np.unique(ss[1])
    assert len(official_training)==21 and len(official_test)==9 and not set(official_training)&set(official_test)
    order=np.random.default_rng(20261028).permutation(official_training)
    roles=dict(train=sorted(order[5:].tolist()),validation=sorted(order[:5].tolist()),test=sorted(official_test.tolist()))
    indices={k:np.flatnonzero(np.isin(subjects,v)) for k,v in roles.items()}
    assert all(np.all(np.bincount(y[v],minlength=6)>0) for v in indices.values())
    for name,values in [('x',x),('y',y),('subjects',subjects)]:np.save(OUT/('ucihar_'+name+'.npy'),values)
    mean=x[indices['train']].mean(axis=(0,2),dtype=np.float64)
    std=x[indices['train']].std(axis=(0,2),dtype=np.float64)
    assert np.all(std>0)
    files=[]
    for seed in [24,25]+list(range(40,50)):
        for alpha in ([.3] if seed<40 else [.1,.3,1.]):
            rng=np.random.default_rng(np.random.SeedSequence([93000,seed]))
            shards,moved=partition(indices['train'],y,6,rng,5,alpha)
            suffix='' if alpha==.3 else '_alpha'+str(alpha).replace('.','p')
            record=dict(dataset='ucihar',seed=seed,alpha=alpha,clients=[v.tolist() for v in shards],
                client_holdout=[],holdout_owner=[],validation=indices['validation'].tolist(),test=indices['test'].tolist(),
                mean=mean.tolist(),std=std.tolist(),minimum_count_repair_moves=moved,
                training_size_summary=dict(min=min(map(len,shards)),max=max(map(len,shards)),total=sum(map(len,shards)),
                                           median=float(np.median(list(map(len,shards))))),subject_ids=roles)
            path=OUT/f'ucihar_split_{seed}{suffix}.json';dump(path,record);files.append(path.name)
    record=dict(source_url=URL,doi='10.24432/C54S4K',archive_sha256=sha(raw),windows=len(y),channels=3,window_length=128,
        channel_names=['total_acc_x','total_acc_y','total_acc_z'],classes=['Walking','Upstairs','Downstairs','Sitting','Standing','Lying'],
        subjects=30,split_subjects=roles,mean=mean.tolist(),std=std.tolist(),
        split_counts={k:dict(windows=len(v),class_counts=np.bincount(y[v],minlength=6).tolist()) for k,v in indices.items()},
        test_access_policy='Official test subjects retained. All v8 hyperparameters selected only on validation subjects before final evaluation.',
        virtual_clients=600,minimum_training_windows=5,prepared_sha256={f'ucihar_{n}.npy':sha(OUT/f'ucihar_{n}.npy') for n in ['x','y','subjects']},
        split_sha256={n:sha(OUT/n) for n in files})
    dump(OUT/'ucihar_data_audit.json',record)
    audit=json.loads((OUT/'data_audit.json').read_text());audit['ucihar']=record
    audit['prepared_sha256'].update(record['prepared_sha256']);dump(OUT/'data_audit.json',audit)
    print('UCI_HAR_PREPARED',len(y),{k:len(v) for k,v in indices.items()},flush=True)

if __name__=='__main__':prepare()
