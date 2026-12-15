"""Controlled, paired one-window admission microbenchmark. No training labels or test outcomes."""
from pathlib import Path
import hashlib, itertools, json, csv, time, tracemalloc, platform, os
import scipy
import numpy as np
from matching import assign
ROOT=Path(__file__).resolve().parent
K=30
BYTES=143654
BUDGETS=(10,12,16,24)
METHODS=('exact','greedy','random')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(seed,n,m,regime):
    rng=np.random.default_rng(np.random.SeedSequence([20261215,seed,n,m]))
    split=json.loads((ROOT/'data/prepared'/f'cifar_split_{seed}.json').read_text())
    sizes=rng.choice([len(x) for x in split['clients']],size=n)
    ep=rng.integers(1,4,n)
    power=rng.uniform(.8,1.4,n)
    avail=np.flatnonzero(rng.random(n)<.35/.43)
    rate=np.clip(rng.lognormal(np.log(8e6),.45,(n,m)),1e6,25e6)
    if regime=='hotspot':
        rate[:,3:]*=.18
    if regime=='scarce':
        # Severe common outage. Only 36 clients have links, and each has
        # one or two usable nearby endpoints. All 36 still announce status.
        avail=np.sort(rng.choice(n,36,replace=False))
        mask=np.zeros((n,m),bool)
        for i in avail:
            js=rng.choice(m,1+int(rng.random()<.60),replace=False)
            mask[i,js]=True
        rate[~mask]=200000.
    rate=rate[avail].astype(np.float32).astype(np.float64)
    local=((.06*ep+.04)*np.ceil(sizes/64))[avail]
    return rate,local,power[avail]

def graph(rate,local,power,cap,auth):
    q=(cap+1)/360+auth
    a=np.clip(np.floor((.350-q+.012)/(BYTES/rate+.012)),0,3)
    cost=local[:,None]+power[:,None]*BYTES/rate*(1+.06+.06**2)
    return np.where(1-.06**a>=.90,cost,np.inf)

def test_fixture():
    # Every client is needed. Client 0 can move to the second endpoint.
    a=np.full((30,6),np.inf)
    a[0,:2]=[.11,.15]
    for i in range(1,6):a[i,0]=.14
    for i in range(6,10):a[i,1]=.16
    for i in range(10,30):a[i,2+(i-10)//5]=.18
    o=assign(a,30,5,'exact',60,0)
    g=assign(a,30,5,'greedy',60,0)
    assert o is not None and abs(o[2]-5.09)<1.e-8 and g is None
    return dict(exact=o[2],greedy_feasible=False,role="Constructed exception only, excluded from measured frequencies")

def run():
    import subprocess
    check=json.loads((ROOT/'scheduler_lock.json').read_text())
    for f,expected in check.items():assert sha(ROOT/f)==expected
    dest=ROOT/'stress';dest.mkdir(exist_ok=True)
    profile=json.loads((ROOT/'security_profile.json').read_text())['records']
    auth=np.interp(BYTES-28,[x['payload_bytes'] for x in profile],[x['decrypt_median_s'] for x in profile])
    fixture=test_fixture()
    order=np.random.default_rng(101215)
    for rule in METHODS:assign(np.ones((100,12)),K,5,rule,60,0)
    designs=list(itertools.product(range(60,70),(300,600,1200,2400),(6,12,24),('balanced','hotspot','scarce')))
    order.shuffle(designs)
    rec=[]
    for idx,(seed,n,m,reg) in enumerate(designs):
        rates,local,power=inputs(seed,n,m,reg)
        for cap in (3,5,10,15):
            cost=graph(rates,local,power,cap,auth)
            bound=cost.min(1)
            rank=np.argsort(bound,kind="stable")[:K]
            load=np.bincount(cost[rank].argmin(1),minlength=m)
            methods=list(METHODS);order.shuffle(methods)
            results={}
            for rule in methods:
                ts=[]
                for rep in range(3):
                    t=time.perf_counter_ns()
                    cand=assign(cost,K,cap,rule,seed,0)
                    ts.append((time.perf_counter_ns()-t)/1e6)
                tracemalloc.start()
                repeat=assign(cost,K,cap,rule,seed,0)
                peak=tracemalloc.get_traced_memory()[1]/1048576
                tracemalloc.stop()
                joules=None
                if cand is not None:
                    rows,js,joules=cand
                    assert len(set(rows))==K and np.bincount(js).max()<=cap and np.isfinite(joules)
                    assert abs(cost[rows,js].sum()-joules)<1e-9 and abs(repeat[2]-joules)<1e-9
                else:assert repeat is None
                results[rule]=(joules,float(np.median(ts)),peak)
            opt=results['exact'][0]
            if np.isfinite(bound[rank]).all() and load.max()<=cap:
                assert opt is not None and abs(opt-bound[rank].sum())<1e-8
            reserve=112*len(rates)+n*68+3*K*BYTES
            assert reserve<=16e6
            for rule,(energy,ms,mb) in results.items():
                if energy is not None:assert opt is not None and opt<=energy+1e-8
                for budget in BUDGETS:
                    rec.append(dict(seed=seed,population=n,available=len(rates),endpoints=m,capacity=cap,regime=reg,
                       possible_volume=int(cap*m>=K),preference_peak=int(load.max()),budget=budget,rule=rule,
                       onebit_j=energy,feasible=int(energy is not None and energy<=budget),
                       excess_j=energy-opt if energy is not None else None,solver_ms=ms,peak_MiB=mb))
        if (idx+1)%30==0:print('SCENARIOS',idx+1,len(designs),flush=True)
    assert len(rec)==17280
    p=dest/'stress.csv'
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rec[0]));w.writeheader();w.writerows(rec)
    cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown')
    info=dict(status='passed',states=1440,budget_checks=5760,method_records=len(rec),seed_count=10,
              solver_repetitions=3,fixture=fixture,measured_peak='tracemalloc extra allocation in a separate call, excluding common cost matrix and untraced native work',
              cpu=cpu,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,job=os.environ.get('PBS_JOBID'),csv_sha256=sha(p))
    (dest/'receipt.json').write_text(json.dumps(info,indent=2))
    print('STRESS_COMPLETE',info)
if __name__=='__main__':run()
