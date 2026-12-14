"""Fed-CBS sequential QCID sampling under registered training histograms.

Zhang et al., ICML 2023, equations in Section 3.3. The published beta_m=m,
exploration coefficient 10 and QCID floor 1e-20 are retained. The shared
experiment wrapper supplies availability, variable prefix size and transport.
"""
import numpy as np

def qcid(histograms):
    h=np.asarray(histograms,dtype=np.float64)
    if h.ndim==1:h=h[None,:]
    total=h.sum(1,keepdims=True)
    if np.any(total<=0):raise ValueError('QCID requires positive training support')
    return np.square(h/total-1/h.shape[1]).sum(1)

def fedcbs_order(hist,eligible,participations,round_id,seed,limit,exploration=10.,floor=1e-20):
    eligible=np.asarray(eligible,dtype=np.int64)
    rng=np.random.default_rng(np.random.SeedSequence([seed,round_id,61547]))
    remaining=np.ones(len(eligible),dtype=bool)
    accumulated=np.zeros(hist.shape[1],dtype=np.float64)
    result=[]
    for m in range(1,min(limit,len(eligible))+1):
        positions=np.flatnonzero(remaining)
        value=np.maximum(qcid(hist[eligible[positions]]+accumulated),floor)
        logweight=-m*np.log(value)
        if m==1 and round_id>0:
            bonus=exploration*np.sqrt(3*np.log(round_id+1)/(2*participations[eligible[positions]]))
            logweight=np.logaddexp(logweight,np.log(np.maximum(bonus,1e-300)))
        weight=np.exp(logweight-logweight.max());weight/=weight.sum()
        row=int(rng.choice(positions,p=weight));client=int(eligible[row])
        result.append(client);accumulated+=hist[client];remaining[row]=False
    rest=eligible[remaining].copy();rng.shuffle(rest)
    return np.asarray(result+rest.tolist(),dtype=np.int64)
