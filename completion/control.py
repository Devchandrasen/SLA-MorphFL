from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from wire import packed_length,WIRE_OVERHEAD,CONTROL_BYTES
from sampling import fedcbs_order

@dataclass
class Config:
    dataset:str="cifar"
    method:str="sla"
    seed:int=0
    attack:float=0.
    trim:float=.1
    alpha:float=.3
    rate:float=8.
    drop:float=.06
    budget:float=16e6
    energy:float=24.
    rounds:int=120
    kmax:int=60
    kmin:int=30
    deadline:float=.350
    batch_clients:int=12
    lr:float=.01
    validation_only:bool=False
    coverage_strength:float=0.
    coverage_target_mix:float=.5
    balance_power:float=0.
    loss_name:str="ce"
    logit_tau:float=1.
    proximal:float=.001
    server_momentum:float=.85
    split_id:int=0
    legacy_admission:bool=False
    recovery:bool=True
    aggregation_rule:str=""
    coverage_rule:str="log"
    energy_completion:bool=False

    @property
    def forward_batches(self):return 3 if self.loss_name=="fedlf" else 2

    def training_energy(self,n,epochs):
        return (.06*np.asarray(epochs)+.02*self.forward_batches)*np.ceil(np.asarray(n)/64)


    @property
    def full_family(self):return self.method not in {"fedavg","hiflash","hiflash_q","hiflash_qr","ocean_qr"}
    @property
    def compressed(self):return self.method not in {"fedavg","hiflash"}
    @property
    def ef(self):return self.compressed and self.method!="noef"
    @property
    def robust(self):return bool(self.aggregation_rule) or self.method in {"coverage","targetmatch","nocoverage","sla","static","random","static_random","fixed1","noef","fedavg_qr","hiflash_qr","ocean_qr","fedlc_qr","fedlf_qr","fedacg_qr","fedcbs_qr","fedcbs_acg_qr"}
    @property
    def asynchronous(self):return self.method.startswith("hiflash")

def greedy_assign(cost,capacity=15):
    k,m=cost.shape
    unassigned=list(range(k));assign=np.full(k,-1,np.int64);opened=[]
    while unassigned:
        candidates=[]
        for j in range(m):
            if j in opened:continue
            order=sorted([i for i in unassigned if np.isfinite(cost[i,j])],key=lambda i:(cost[i,j],i))[:capacity]
            if order:candidates.append(((.02+sum(cost[i,j] for i in order))/len(order),j,order))
        if not candidates:return None
        _,j,chosen=min(candidates,key=lambda z:(z[0],z[1]))
        opened.append(j)
        for i in chosen:assign[i]=j;unassigned.remove(i)
    return assign

def jsdiv(p,q):
    p=p/max(p.sum(),1);q=q/max(q.sum(),1);m=(p+q)/2
    x=np.sum(np.where(p>0,p*np.log2(np.maximum(p,1e-20)/np.maximum(m,1e-20)),0))
    y=np.sum(np.where(q>0,q*np.log2(np.maximum(q,1e-20)/np.maximum(m,1e-20)),0))
    return .5*(x+y)

class Controller:
    def __init__(self,cfg,learning):
        self.cfg=cfg;self.learning=learning;self.n=learning.n.astype(float)
        self.nu=self.n/self.n.max();self.g=np.full(600,.5);self.err=np.ones((600,4))
        self.last=np.full(600,-20);self.last_assignment=np.full(600,-1,np.int64)
        self.q=np.zeros(3);self.client_energy_q=np.zeros(600)
        self.drop_hat=np.full((600,12),cfg.drop)
        self.previous_load=np.zeros(12)
        self.lengths=np.array([packed_length(learning.layout,q)+WIRE_OVERHEAD for q in [1,2,4,8,32]])
        self.static_map=None
        self.global_hist=learning.hist.sum(0)
        self.participations=np.ones(600,dtype=np.int64)
        self.last_decision={}

    def predictions(self,ids,assign,qids,trace,epochs,loads=None):
        cfg=self.cfg
        sizes=self.lengths[qids]
        rates=trace["rates"][ids,assign]
        drops=self.drop_hat[ids,assign]
        attempts=1+drops+drops*drops
        if loads is None:loads=np.bincount(assign,minlength=12)
        verify=np.array([trace["verify_cost"](int(size)-WIRE_OVERHEAD) for size in sizes])
        queue=(loads[assign]+1)/(2*180)+verify
        tx=sizes/rates
        if cfg.legacy_admission:
            p=(1-drops**3)*(queue+3*tx+.024<=cfg.deadline)
        else:
            # Success on the a-th attempt requires a complete transmissions and
            # a-1 backoffs. No future drop outcomes enter this prediction.
            attempts_on_time=np.clip(np.floor((cfg.deadline-queue+.012)/(tx+.012)),0,3).astype(int)
            p=np.where(attempts_on_time>0,1-drops**attempts_on_time,0.)
        b=sizes*attempts
        e=cfg.training_energy(self.n[ids],epochs)+trace["power"][ids]*sizes/rates*attempts
        return p,b,e

    def assignment_cost(self,ids,trace,epochs):
        sizes=self.lengths[0];r=trace["rates"][ids]
        d=self.drop_hat[ids]
        queue=(self.previous_load[None,:]+1)/(2*180)+trace["verify_cost"](sizes-WIRE_OVERHEAD)
        tx=sizes/r
        l=queue+tx*(1+d+d*d)+.012*(d+d*d)
        if self.cfg.legacy_admission:
            p=(1-d**3)*(queue+3*tx+.024<=self.cfg.deadline)
        else:
            a=np.clip(np.floor((self.cfg.deadline-queue+.012)/(tx+.012)),0,3).astype(int)
            p=np.where(a>0,1-d**a,0.)
        e=trace["power"][ids,None]*sizes/r*(1+d+d*d)
        switch=(self.last_assignment[ids,None]>=0)&(np.arange(12)[None,:]!=self.last_assignment[ids,None])
        return .5*l/self.cfg.deadline+.3*(1-p)+.2*e/(self.cfg.energy/self.cfg.kmax)+.01*switch

    def hiflash_assignment(self,ids,trace):
        # Published JS-divergence/response-time ingredients, adapted to the
        # common per-window capacity and observable-link model.
        hist=np.zeros((12,self.learning.classes));assign=np.full(len(ids),-1,np.int64)
        loads=np.zeros(12,np.int64)
        for row,i in enumerate(ids):
            choices=[]
            for j in range(12):
                if loads[j]>=15:continue
                latency=self.lengths[3 if self.cfg.compressed else 4]/trace["rates"][i,j]+(loads[j]+1)/180
                choices.append((jsdiv(hist[j]+self.learning.hist[i],self.global_hist)+latency/self.cfg.deadline,j))
            if not choices:return None
            _,j=min(choices);assign[row]=j;loads[j]+=1;hist[j]+=self.learning.hist[i]
        return assign

    def choose(self,trace,epochs,t):
        cfg=self.cfg;eligible=np.flatnonzero(trace["available"])
        self.last_decision=dict(invalid_byte_prefixes=0,invalid_energy_prefixes=0,
                                invalid_delivery_prefixes=0,completion_status='not_attempted')
        base_control=len(eligible)*CONTROL_BYTES
        if t==0:base_control+=600*(self.learning.classes*4+WIRE_OVERHEAD)
        if len(eligible)<cfg.kmin:return None,base_control
        cost=self.assignment_cost(eligible,trace,epochs[eligible])
        if self.static_map is None:
            allcost=self.assignment_cost(np.arange(600),trace,epochs)
            self.static_map=allcost.argmin(1)
        random=np.random.default_rng(np.random.SeedSequence([cfg.seed,t,44917])).random(600)
        if cfg.method=="ocean_qr":
            # OCEAN deficit-queue adaptation to independent measured uplinks:
            # no claim to implement its shared-radio Shannon bandwidth solver.
            er=cfg.training_energy(self.n[eligible],epochs[eligible])
            j=cost.argmin(1);er+=trace["power"][eligible]*self.lengths[0]/trace["rates"][eligible,j]
            score=1-self.client_energy_q[eligible]*er
        elif cfg.method in {"coverage","targetmatch","nocoverage","sla","static","fixed1","noef","norobust"}:
            j=cost.argmin(1)
            p,b,e=self.predictions(eligible,j,np.zeros(len(eligible),int),trace,epochs[eligible],self.previous_load)
            q=self.q
            score=self.nu[eligible]*self.g[eligible]*p+.05*np.minimum(1,(t-self.last[eligible])/20)
            score-=q[0]*(1-p)/.9+q[1]*b/(cfg.budget/3)+q[2]*e/(.9*cfg.energy)
        else:score=random[eligible]
        order=eligible[np.lexsort((eligible,-score))]
        if cfg.method.startswith('fedcbs'):
            order=fedcbs_order(self.learning.hist,eligible,self.participations,t,cfg.seed,cfg.kmax)
        if cfg.coverage_strength>0 and cfg.method not in {"random","static_random"}:
            # Greedy marginal gain of a concave class coverage potential.
            # Counts are training-only authenticated registration metadata.
            proportions=self.learning.hist[eligible]/self.n[eligible,None]
            prior=self.global_hist/self.global_hist.sum()
            target=(1-cfg.coverage_target_mix)*prior+cfg.coverage_target_mix/self.learning.classes
            smoothing=self.learning.classes*target
            covered=np.zeros(self.learning.classes)
            remaining=np.ones(len(eligible),bool);chosen=[]
            for _ in range(min(cfg.kmax,len(eligible))):
                if cfg.coverage_rule=='log':
                    gain=np.sum(target*(np.log1p((covered+proportions)/smoothing)-np.log1p(covered/smoothing)),axis=1)
                    gain=gain/max(float(gain[remaining].max()),1e-12)
                elif cfg.coverage_rule=='quadratic':
                    previous=0. if not chosen else 1-.5*np.sum((covered/len(chosen)-target)**2)
                    gain=1-.5*np.sum(((covered+proportions)/(len(chosen)+1)-target)**2,axis=1)-previous
                    gain=gain/max(float(np.abs(gain[remaining]).max()),1e-12)
                else:raise ValueError('Unknown coverage rule: '+cfg.coverage_rule)
                ranking=np.where(remaining,score+cfg.coverage_strength*gain,-np.inf)
                row=int(np.argmax(ranking));chosen.append(int(eligible[row]))
                covered+=proportions[row];remaining[row]=False
            order=np.array(chosen+order[~np.isin(order,chosen)].tolist(),dtype=np.int64)
        hiflash_all=self.hiflash_assignment(order[:cfg.kmax],trace) if cfg.asynchronous else None
        if not cfg.compressed:
            ids=order[:cfg.kmax]
            if cfg.asynchronous:assign=hiflash_all
            else:assign=self.static_map[ids]
            return {"ids":ids,"assign":assign,"qids":np.full(len(ids),4),"score":None},base_control
        best=None;best_score=-np.inf
        for k in range(min(cfg.kmax,len(order)),cfg.kmin-1,-1):
            ids=order[:k]
            if cfg.asynchronous:assign=hiflash_all[:k] if hiflash_all is not None else None
            elif cfg.method in {"static","static_random"}:
                assign=self.static_map[ids]
                if np.bincount(assign,minlength=12).max()>15:continue
            else:
                assign=greedy_assign(self.assignment_cost(ids,trace,epochs[ids]))
            if assign is None:continue
            candidate=self.action(ids,assign,trace,epochs)
            if candidate is None:continue
            phi=candidate['score']
            if phi>best_score+1e-12 or (abs(phi-best_score)<=1e-12 and (best is None or k>len(best['ids']))):
                best_score=phi;best=candidate
        if best is None and cfg.recovery and cfg.method not in {'static','static_random'} and not cfg.asynchronous:
            # Bounded fallback uses only observed links and current predictions.
            # A worst-capacity mean queue protects earlier assignments as later
            # clients are added. Prefix ranking remains unchanged among clients
            # that have a feasible free endpoint.
            recovery_ids=[];recovery_assign=[];loads=np.zeros(12,dtype=int)
            for client in order:
                choices=np.flatnonzero(loads<15)
                if not len(choices):break
                ii=np.full(len(choices),client,dtype=int)
                pp,_,_=self.predictions(ii,choices,np.zeros(len(choices),int),trace,epochs[ii],np.full(12,15))
                choices=choices[pp>=.9]
                if not len(choices):continue
                costs=self.assignment_cost(np.array([client]),trace,epochs[[client]])[0,choices]
                j=int(choices[np.argmin(costs)])
                recovery_ids.append(int(client));recovery_assign.append(j);loads[j]+=1
                if len(recovery_ids)>=cfg.kmax:break
            for k in range(len(recovery_ids),cfg.kmin-1,-1):
                candidate=self.action(np.array(recovery_ids[:k]),np.array(recovery_assign[:k]),trace,epochs)
                if candidate is not None and (best is None or candidate['score']>best['score']+1e-12):
                    candidate['recovery_used']=True;best=candidate
        if best is None and cfg.energy_completion and cfg.recovery and cfg.method not in {'static','static_random'} and not cfg.asynchronous:
            best=self.energy_feasible_completion(eligible,trace,epochs)
        return best,base_control

    def energy_feasible_completion(self,eligible,trace,epochs):
        """Find a minimum predicted energy K_min one-bit matching if it exists.

        Link eligibility uses the full endpoint-capacity mean queue. Dummy slots
        let all but K_min clients remain unassigned. Positive real costs ensure
        exactly K_min real assignments. This is a feasibility witness under the
        conservative predictor, not an optimal learning policy or delivery guarantee.
        """
        from scipy.optimize import linear_sum_assignment
        cfg=self.cfg;n=len(eligible);k=cfg.kmin
        self.last_decision['completion_status']='insufficient_available'
        if n<k:return None
        control=n*CONTROL_BYTES
        if trace.get('round',0)==0:control+=600*(self.learning.classes*4+WIRE_OVERHEAD)
        self.last_decision['completion_status']='byte_infeasible'
        if control+3*k*self.lengths[0]>cfg.budget:return None
        endpoints=12;capacity=15
        ii=np.repeat(eligible,endpoints);jj=np.tile(np.arange(endpoints),n)
        p,_,energy=self.predictions(ii,jj,np.zeros(len(ii),int),trace,epochs[ii],np.full(endpoints,capacity))
        costs=np.where(p.reshape(n,endpoints)>=.9,energy.reshape(n,endpoints),np.inf)
        real=np.repeat(costs,capacity,axis=1)
        augmented=np.concatenate([real,np.zeros((n,n-k))],axis=1)
        self.last_decision['completion_status']='no_conservative_link_matching'
        try:rows,slots=linear_sum_assignment(augmented)
        except ValueError:return None
        selected=slots<endpoints*capacity
        rows=rows[selected];slots=slots[selected]
        if len(rows)!=k:raise AssertionError('Energy completion selected a wrong service volume')
        ids=eligible[rows];assign=slots//capacity
        minimum=float(costs[rows,assign].sum())
        self.last_decision.update(completion_status='energy_infeasible',minimum_completion_energy=minimum)
        if minimum>cfg.energy:return None
        candidate=self.action(ids,assign,trace,epochs)
        if candidate is None:raise AssertionError('Conservative energy matching failed the common admission check')
        candidate.update(recovery_used=True,energy_completion_used=True,
                         completion_onebit_energy=minimum)
        self.last_decision['completion_status']='feasible_matching'
        return candidate

    def action(self,ids,assign,trace,epochs):
            cfg=self.cfg;k=len(ids)
            base_control=int(trace['available'].sum())*CONTROL_BYTES
            if trace.get('round',0)==0:base_control+=600*(self.learning.classes*4+WIRE_OVERHEAD)
            costs=self.assignment_cost(ids,trace,epochs[ids])[np.arange(k),assign].sum()/k+.02*len(np.unique(assign))/k
            qi=np.zeros(k,int)
            ps=[];bs=[];es=[]
            for qv in range(4):
                p,b,e=self.predictions(ids,assign,np.full(k,qv),trace,epochs[ids])
                ps.append(p);bs.append(b);es.append(e)
            p=np.stack(ps,1);b=np.stack(bs,1);e=np.stack(es,1)
            invalid=[base_control+3*self.lengths[qi].sum()>cfg.budget,e[:,0].sum()>cfg.energy,p[:,0].mean()<.9]
            for name,flag in zip(['invalid_byte_prefixes','invalid_energy_prefixes','invalid_delivery_prefixes'],invalid):
                if flag:self.last_decision[name]=self.last_decision.get(name,0)+1
            if any(invalid):return None
            queue=self.q if cfg.full_family else np.zeros(3)
            row=np.arange(k)
            B=float(b[:,0].sum()+base_control);E=float(e[:,0].sum());U=float(p[:,0].mean())
            G=float(np.mean(self.nu[ids]*self.g[ids]*p[:,0]*(1-self.err[ids,0])))
            reserve=base_control+3*self.lengths[qi].sum()
            phi=G-queue[0]*(1-U)/.9-queue[1]*B/(cfg.budget/3)-queue[2]*E/(.9*cfg.energy)-costs
            if cfg.coverage_strength>0:
                mass=(self.learning.hist[ids]/self.n[ids,None]).sum(0)
                prior=self.global_hist/self.global_hist.sum()
                target=(1-cfg.coverage_target_mix)*prior+cfg.coverage_target_mix/self.learning.classes
                if cfg.coverage_rule=='log':
                    value=float(np.sum(target*np.log1p(mass/(self.learning.classes*target)))/np.log1p(k/self.learning.classes))
                elif cfg.coverage_rule=='quadratic':value=1-.5*float(np.sum((mass/k-target)**2))
                else:raise ValueError('Unknown coverage rule: '+cfg.coverage_rule)
                phi+=cfg.coverage_strength*value
            if cfg.method!="fixed1":
                for _ in range(3*k):
                    new=np.minimum(qi+1,3)
                    db=b[row,new]-b[row,qi];de=e[row,new]-e[row,qi]
                    du=(p[row,new]-p[row,qi])/k
                    dg=self.nu[ids]*self.g[ids]*(p[row,new]*(1-self.err[ids,new])-p[row,qi]*(1-self.err[ids,qi]))/k
                    dr=3*(self.lengths[new]-self.lengths[qi])
                    gain=dg+queue[0]*du/.9-queue[1]*db/(cfg.budget/3)-queue[2]*de/(.9*cfg.energy)
                    feasible=(qi<3)&(reserve+dr<=cfg.budget)&(E+de<=cfg.energy)&(U+du>=.9)
                    gain=np.where(feasible,gain,-np.inf)
                    i=int(np.argmax(gain))
                    if gain[i]<=0:break
                    B+=db[i];E+=de[i];U+=du[i];G+=dg[i];reserve+=dr[i];phi+=gain[i];qi[i]+=1
            return {"ids":ids.copy(),"assign":assign.copy(),"qids":qi.copy(),"score":float(phi),
                    "predicted_delivery":U,"reserved_bytes":int(reserve),"predicted_energy":E,'recovery_used':False}

    def update(self,action,metrics,utilities,distortions,round_id,events):
        cfg=self.cfg
        z=np.array([(.9-metrics["delivery"])/.9,metrics["bytes"]/(cfg.budget/3)-1,
                    metrics["energy"]/(.9*cfg.energy)-1])
        self.q=np.maximum(0,self.q+z)
        if action is not None:
            ids=action["ids"];self.g[ids]=.9*self.g[ids]+.1*utilities
            self.participations[ids]+=1
            self.err[ids]=distortions;self.last[ids]=round_id
            self.last_assignment[ids]=action["assign"];self.previous_load=np.bincount(action["assign"],minlength=12)
        used=np.zeros(600)
        for event in events:
            i=event["client"];j=event["endpoint"];used[i]=event["energy"]
            for a in event["attempts"]:
                if a["complete_tx"]:
                    self.drop_hat[i,j]=.9*self.drop_hat[i,j]+.1*float(a["link_drop"])
        self.client_energy_q=np.maximum(0,self.client_energy_q+used-cfg.energy/600)
