from __future__ import annotations
import math
import numpy as np
import torch

def aggregate_group(vectors,clients,n_samples,kind="proposed",trim=.1):
    count=len(clients)
    if not count:return None,0.,[],False
    ids=np.array(clients,np.int64)
    n=torch.as_tensor(n_samples[ids],device=vectors.device,dtype=torch.float32)
    fallback=False
    if kind in {"proposed","median","trimmed"}:
        ordered=torch.sort(vectors,dim=0).values
        centre=(ordered[(count-1)//2]+ordered[count//2])*.5
    if kind=="median":return centre,float(n.sum()),ids.tolist(),False
    if kind=="trimmed":
        k=min(int(trim*count),(count-1)//2)
        value=ordered[k:count-k].mean(0)
        return value,float(n.sum()),ids.tolist(),False
    if kind=="krum":
        f=math.ceil(.2*count)
        if count<=2*f+2:
            ordered=torch.sort(vectors,dim=0).values
            return (ordered[(count-1)//2]+ordered[count//2])*.5,float(n.sum()),ids.tolist(),True
        # cdist supports high-dimensional float32 vectors; use explicit squared
        # differences to avoid cancellation in dot-product distance identities.
        distances=torch.stack([(vectors-vectors[i]).square().sum(1) for i in range(count)])
        distances.fill_diagonal_(float("inf"))
        scores=distances.sort(dim=1).values[:,:count-f-2].sum(1)
        winner=int(scores.argmin())
        return vectors[winner],float(n.sum()),[int(ids[winner])],False
    if kind=="proposed":
        deviation=(vectors-centre).square().mean(1).sqrt()
        ordered_d=torch.sort(deviation).values
        scale=((ordered_d[(count-1)//2]+ordered_d[count//2])*.5).clamp_min(1e-8)
        k=min(int(trim*count),count-1)
        order=sorted(range(count),key=lambda i:(float(deviation[i]),int(ids[i])))
        keep=order[:count-k]
        alpha=n[keep]/(1+deviation[keep]/scale)
        total=alpha.sum()
        value=(vectors[keep]*alpha[:,None]).sum(0)/total
        return value,float(total),ids[keep].tolist(),fallback
    if kind=="mean":
        return (vectors*n[:,None]).sum(0)/n.sum(),float(n.sum()),ids.tolist(),False
    raise ValueError(kind)
