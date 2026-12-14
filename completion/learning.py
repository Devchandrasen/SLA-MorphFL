from __future__ import annotations
from pathlib import Path
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, vmap
from models import make_model, Layout

ROOT=Path(__file__).resolve().parent

def clip_client_gradients(grads,max_norm=1.):
    """Clip each client's loss-gradient norm across all model tensors.

    This common optimizer safeguard precedes weight decay and momentum. Float64
    reductions avoid overflow in the norm calculation itself. No norm or scale
    is shared between clients in the vectorized batch.
    """
    first=next(iter(grads.values()))
    squared=torch.zeros(len(first),device=first.device,dtype=torch.float64)
    for value in grads.values():
        work=value.double();work.square_()
        squared+=work.flatten(1).sum(1)
        del work
    norm=squared.sqrt()
    if not torch.isfinite(norm).all():raise FloatingPointError("Nonfinite local gradient")
    scale=(max_norm/norm.clamp_min(max_norm)).to(first.dtype)
    for name,value in grads.items():
        grads[name]=value*scale.view((len(first),)+(1,)*(value.ndim-1))
    return grads

class Learning:
    def __init__(self,dataset,seed,device="cuda",alpha=.3,batch_clients=12,lr=.01,cfg=None):
        self.dataset=dataset;self.seed=seed;self.device=device;self.batch_clients=batch_clients
        self.lr=lr;self.cfg=cfg
        self.loss_name=getattr(cfg,"loss_name","ce")
        self.balance_power=getattr(cfg,"balance_power",0.)
        prepared=ROOT/"data"/"prepared"
        suffix="" if alpha==.3 else "_alpha"+str(alpha).replace(".","p")
        split_id=getattr(cfg,"split_id",0)
        if split_id:suffix+="_subject"+str(split_id)
        self.split=json.loads((prepared/f"{dataset}_split_{seed}{suffix}.json").read_text())
        self.clients=[np.array(x,np.int64) for x in self.split["clients"]]
        self.n=np.array([len(x) for x in self.clients])
        self.classes=10 if dataset=="cifar" else 6
        raw=np.load(prepared/f"{dataset}_x.npy")
        self.x=torch.from_numpy(raw).to(device);del raw
        labels=np.load(prepared/f"{dataset}_y.npy")
        self.y=torch.from_numpy(labels).long().to(device)
        self.labels=labels
        self.hist=np.stack([np.bincount(labels[x],minlength=self.classes) for x in self.clients])
        counts=self.hist.sum(0).astype(float)
        weights=(counts.mean()/np.maximum(counts,1))**self.balance_power
        weights/=np.dot(weights,counts/counts.sum())
        self.class_weights=torch.tensor(weights,device=device,dtype=torch.float32)
        self.hist_tensor=torch.tensor(self.hist,device=device,dtype=torch.float32)
        shape=(1,3,1,1) if dataset=="cifar" else (1,3,1)
        self.mean=torch.tensor(self.split["mean"],device=device).view(shape)
        self.std=torch.tensor(self.split["std"],device=device).view(shape)
        torch.manual_seed(12000+seed)
        cpu_model=make_model(dataset)
        self.layout=Layout(cpu_model)
        self.initial=self.layout.flat(dict(cpu_model.named_parameters())).detach().to(device)
        self.model=make_model(dataset).to("meta")
        del cpu_model
        self.grad_loss=vmap(grad_and_value(self.loss),in_dims=(0,0,0,0,0,0))
        self.batch_loss=vmap(self.ce_loss,in_dims=(0,0,0,0))
        self.batch_features=vmap(self.features_and_logits,in_dims=(0,0))

    def features(self,ids):
        z=self.x[ids].float()
        if self.dataset=="cifar":z=z/255.
        # Prefix (client,batch) needs one extra axis on normalization constants.
        mu=self.mean if z.ndim==self.mean.ndim else self.mean.unsqueeze(0)
        sd=self.std if z.ndim==self.std.ndim else self.std.unsqueeze(0)
        return (z-mu)/sd

    def features_and_logits(self,params,x):
        return functional_call(self.model,params,(x,True))

    def ce_loss(self,params,x,y,mask):
        logits=functional_call(self.model,params,(x,))
        values=F.cross_entropy(logits,y,reduction="none")
        return (values*mask).sum()/mask.sum().clamp_min(1)

    def loss(self,params,x,y,mask,counts,centres):
        features,logits=self.features_and_logits(params,x)
        denominator=mask.sum().clamp_min(1)
        if self.loss_name=="fedlc":
            logits=logits-getattr(self.cfg,"logit_tau",1.)*counts.clamp_min(1).pow(-.25)
        elif self.loss_name=="fedlf":
            scale=.25+.75*counts/counts.max().clamp_min(1)
            logits=logits*scale
        values=F.cross_entropy(logits,y,reduction="none")*self.class_weights[y]
        value=(values*mask).sum()/denominator
        if self.loss_name=="fedlf":
            distances=torch.cdist(centres,centres,p=2,compute_mode="donot_use_mm_for_euclid_dist")
            gap=distances.max().clamp_max(100).detach()
            squared=(features[:,None,:]-centres[None,:,:]).square().sum(-1)
            distance=squared.clamp_min(1e-8).sqrt()
            onehot=(y[:,None]==torch.arange(self.classes,device=y.device)).to(features.dtype)
            centred=F.cross_entropy(-distance-onehot*gap,y,reduction="none")
            mean=(features*mask[:,None]).sum(0)/denominator
            centered=(features-mean)*mask[:,None]
            variance=centered.square().sum(0)/(denominator-1).clamp_min(1)
            standardized=centered/torch.sqrt(variance+1e-8)
            correlation=standardized.T@standardized
            off=(correlation.square().sum()-correlation.diagonal().square().sum())
            dimension=features.shape[1]
            decorrelation=off/(dimension*(dimension-1)*denominator)
            value=value+.01*(centred*mask).sum()/denominator+.01*decorrelation*(denominator>1)
        return value

    def initial_centres(self,params,ids,malicious):
        dim=512 if self.dataset=="cifar" else 256
        centres=torch.zeros((len(ids),self.classes,dim),device=self.device)
        if self.loss_name!="fedlf":return centres
        counts=torch.zeros((len(ids),self.classes),device=self.device)
        with torch.no_grad():
            for start in range(0,int(self.n[ids].max()),64):
                index=np.empty((len(ids),64),np.int64);mask=np.zeros((len(ids),64),np.float32)
                for row,i in enumerate(ids):
                    part=self.clients[i][start:start+64];index[row]=self.clients[i][0]
                    index[row,:len(part)]=part;mask[row,:len(part)]=1
                ix=torch.tensor(index,device=self.device);weight=torch.tensor(mask,device=self.device)
                y=self.y[ix];bad=torch.tensor(malicious[ids],device=self.device).view(-1,1)
                y=torch.where(bad,(y+1)%self.classes,y)
                feature,_=self.batch_features(params,self.features(ix))
                membership=F.one_hot(y,self.classes).float()*weight[:,:,None]
                counts+=membership.sum(1)
                centres+=membership.transpose(1,2)@feature
        centres=centres/counts.clamp_min(1)[:,:,None]
        return torch.where((counts>0)[:,:,None],centres,torch.full_like(centres,1e-8))

    def make_batches(self,ids,round_id,epochs,malicious):
        lists=[]
        for client,ep in zip(ids,epochs):
            blocks=[]
            for e in range(int(ep)):
                rng=np.random.default_rng(np.random.SeedSequence([self.seed,round_id,int(client),e,29371]))
                seq=rng.permutation(self.clients[client])
                for a in range(0,len(seq),64):
                    part=seq[a:a+64]
                    index=np.pad(part,(0,64-len(part)),mode="edge")
                    mask=np.arange(64)<len(part)
                    blocks.append((index,mask))
            lists.append(blocks)
        steps=max(map(len,lists))
        indices=np.empty((steps,len(ids),64),np.int64)
        masks=np.zeros((steps,len(ids),64),np.float32)
        for j,blocks in enumerate(lists):
            indices[:,j]=self.clients[ids[j]][0]
            for s,(index,mask) in enumerate(blocks):
                indices[s,j]=index;masks[s,j]=mask
        ti=torch.from_numpy(indices).to(self.device)
        ym=self.y[ti]
        bad=torch.as_tensor(malicious[ids],device=self.device).view(1,-1,1)
        ym=torch.where(bad,(ym+1)%self.classes,ym)
        return ti,ym,torch.from_numpy(masks).to(self.device)

    def full_client_losses(self,params,ids,malicious):
        maxn=int(self.n[ids].max());values=torch.zeros(len(ids),device=self.device)
        counts=torch.zeros_like(values)
        with torch.no_grad():
            for start in range(0,maxn,64):
                index=np.empty((len(ids),64),np.int64);mask=np.zeros((len(ids),64),np.float32)
                for j,i in enumerate(ids):
                    part=self.clients[i][start:start+64]
                    index[j]=self.clients[i][0]
                    if len(part):index[j,:len(part)]=part;mask[j,:len(part)]=1
                ix=torch.from_numpy(index).to(self.device);w=torch.from_numpy(mask).to(self.device)
                y=self.y[ix]
                bad=torch.as_tensor(malicious[ids],device=self.device).view(-1,1)
                y=torch.where(bad,(y+1)%self.classes,y)
                loss=self.batch_loss(params,self.features(ix),y,w)
                c=w.sum(1);values+=loss*c;counts+=c
        return values/counts.clamp_min(1)

    def train(self,selected,base,round_id,epochs,malicious):
        # Group similar local-work counts to avoid padded-gradient work. This
        # changes batching only; each client's data order is keyed independently.
        order=np.argsort(epochs*np.ceil(self.n[selected]/64),kind="stable")
        selected=np.array(selected)[order];epochs=np.array(epochs)[order];base=base[order]
        deltas=torch.empty_like(base);utilities=np.empty(len(selected))
        t0=time.perf_counter()
        for start in range(0,len(selected),self.batch_clients):
            stop=min(start+self.batch_clients,len(selected));ids=selected[start:stop]
            initial=base[start:stop]
            params={k:v.clone() for k,v in self.layout.batched(initial).items()}
            before=self.full_client_losses(params,ids,malicious)
            centres=self.initial_centres(params,ids,malicious)
            local_counts=self.hist_tensor[ids].clone()
            bad=torch.tensor(malicious[ids],device=self.device)
            local_counts=torch.where(bad[:,None],local_counts.roll(1,1),local_counts)
            reference={k:v.detach().clone() for k,v in params.items()} if self.loss_name=="fedacg" else None
            momentum={k:torch.zeros_like(v) for k,v in params.items()}
            ix,ys,masks=self.make_batches(ids,round_id,epochs[start:stop],malicious)
            for step in range(len(ix)):
                x=self.features(ix[step])
                grads,loss=self.grad_loss(params,x,ys[step],masks[step],local_counts,centres)
                if not torch.isfinite(loss).all():raise FloatingPointError("Nonfinite local loss")
                active=masks[step].sum(1)>0
                with torch.no_grad():
                    if reference is not None:
                        for k in grads:grads[k]+=2*getattr(self.cfg,"proximal",.001)*(params[k]-reference[k])
                    grads=clip_client_gradients(grads)
                    for k in params:
                        g=grads[k]+5e-4*params[k]
                        buf=.9*momentum[k]+g
                        shape=(len(ids),)+(1,)*(g.ndim-1)
                        momentum[k]=torch.where(active.view(shape),buf,momentum[k])
                        params[k]=torch.where(active.view(shape),params[k]-getattr(self,"lr",.01)*buf,params[k]).detach()
                del grads,loss
            after=self.full_client_losses(params,ids,malicious)
            utilities[start:stop]=((before-after)/before.clamp_min(1e-8)).clamp(0,1).cpu().numpy()
            trained=torch.cat([params[k].reshape(len(ids),-1) for k in self.layout.names],dim=1)
            deltas[start:stop]=trained-initial
            del params,momentum,trained,centres,reference
        inverse=np.argsort(order)
        torch.cuda.synchronize()
        return deltas[inverse],utilities[inverse],time.perf_counter()-t0

    def evaluate(self,vector,subset="test",return_predictions=False):
        ids=np.array(self.split[subset],np.int64)
        params=self.layout.unflat(vector)
        cm=torch.zeros((self.classes,self.classes),device=self.device,dtype=torch.long)
        pred_all=[];loss_sum=0.
        with torch.no_grad():
            for start in range(0,len(ids),1024):
                index=torch.as_tensor(ids[start:start+1024],device=self.device)
                y=self.y[index]
                logits=functional_call(self.model,params,(self.features(index),))
                pred=logits.argmax(1)
                cm+=torch.bincount(y*self.classes+pred,minlength=self.classes**2).reshape(self.classes,self.classes)
                loss_sum+=float(F.cross_entropy(logits,y,reduction="sum"))
                if return_predictions:pred_all.append(pred.cpu().numpy())
        a=cm.cpu().numpy()
        tp=np.diag(a);den=a.sum(0)+a.sum(1)
        f1=np.divide(2*tp,den,out=np.zeros(self.classes),where=den>0)
        result={"accuracy":float(tp.sum()/max(1,a.sum())),"macro_f1":float(f1.mean()),
                "loss":loss_sum/max(1,a.sum()),"confusion":a.tolist(),"per_class_f1":f1.tolist()}
        if return_predictions:result["predictions"]=np.concatenate(pred_all)
        return result

    def final_fairness(self,vector):
        if self.dataset=="cifar":
            z=self.evaluate(vector,"client_holdout",True)
            true=self.labels[np.array(self.split["client_holdout"])]
            owner=np.array(self.split["holdout_owner"])
            n=np.bincount(owner,minlength=600)
            correct=np.bincount(owner,weights=(z.pop("predictions")==true).astype(float),minlength=600)
            values=correct/n
        else:
            z=self.evaluate(vector,"test",True)
            ids=np.array(self.split["test"])
            s=np.load(ROOT/"data"/"prepared"/(self.dataset+"_subjects.npy"))[ids]
            subjects=np.unique(s)
            true=self.labels[ids];pred=z.pop("predictions")
            values=np.array([(pred[s==i]==true[s==i]).mean() for i in subjects])
            n=np.array([(s==i).sum() for i in subjects])
        denominator=len(values)*float(np.sum(values**2))
        return {"jain":float(values.sum()**2/denominator) if denominator else None,
                "mean":float(values.mean()),"p10":float(np.quantile(values,.1)),
                "minimum":float(values.min()),"values":values.tolist(),"counts":n.tolist()}
