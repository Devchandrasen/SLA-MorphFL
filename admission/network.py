from __future__ import annotations
import struct
import time
import json
from pathlib import Path
import numpy as np
from wire import ProtectedChannel,CONTROL_BYTES

class Network:
    def __init__(self,cfg,run_id,profile=None):
        self.cfg=cfg;self.channel=ProtectedChannel(run_id)
        rng=np.random.default_rng(np.random.SeedSequence([cfg.seed,80477]))
        self.available=rng.random(600)<.35/(.35+.08)
        self.power=rng.uniform(.8,1.4,600)
        self.closest=rng.integers(0,12,600)
        if profile is None:profile=json.loads((Path(__file__).parent/"security_profile.json").read_text())["records"]
        self.profile_x=np.array([r["payload_bytes"] for r in profile])
        self.profile_y=np.array([r["decrypt_median_s"] for r in profile])
    def verify_cost(self,body_length):
        return float(np.interp(body_length,self.profile_x,self.profile_y))

    def trace(self,t):
        rng=np.random.default_rng(np.random.SeedSequence([self.cfg.seed,t,88171]))
        if t:
            u=rng.random(600);self.available=np.where(self.available,u>=.08,u<.35)
        rates=np.clip(rng.lognormal(np.log(self.cfg.rate*1e6),.45,(600,12)),
                      self.cfg.rate*1e6/8,self.cfg.rate*1e6*25/8)
        if self.cfg.congested:
            # A shared fast region and slower peripheral uplinks.
            rates[:,3:] *= .18
        drop=self.cfg.drop+.04*(rates<self.cfg.rate*1e6)-.03*(np.arange(12)[None,:]==self.closest[:,None])
        return {"rates":rates.astype(np.float32).astype(np.float64),"round":t,"drop":drop.clip(0,1),"available":self.available.copy(),
                "uniforms":rng.random((600,12,3)),"service":rng.exponential(1/180,600),
                "power":self.power,"backhaul":rng.normal(.018,.004,6).clip(.008,.035),
                "verify_cost":self.verify_cost}

    def telemetry(self,trace,controller,epochs,t,versions):
        total=0
        for i in np.flatnonzero(trace["available"]):
            data=struct.pack("<If4ffII12f",int(controller.n[i]),float(controller.g[i]),
                             *[float(x) for x in controller.err[i]],float(self.power[i]),int(epochs[i]),int(versions[i]),
                             *[float(x) for x in trace['rates'][i]])
            msg=self.channel.seal(data,int(i),t,int(versions[i]),kind=1)
            assert len(msg)==CONTROL_BYTES
            assert self.channel.open(msg)==data
            total+=len(msg)
        if t==0:
            # All client histograms are registered before availability evolves.
            # The first-window byte ledger debits the complete registration.
            for i in range(600):
                body=controller.learning.hist[i].astype("<u4").tobytes()
                msg=self.channel.seal(body,int(i),t,int(versions[i]),kind=2)
                assert self.channel.open(msg)==body;total+=len(msg)
        return total

    def deliver(self,action,messages,trace,t,training_energy,versions):
        cfg=self.cfg;events=[];arrivals=[]
        for z,(i,j) in enumerate(zip(action["ids"],action["assign"])):
            i=int(i);j=int(j);message=messages[z];rate=trace["rates"][i,j]
            clock=0.;attempts=[];emitted=0;txsec=0.;possible=False
            for a in range(3):
                if clock>=cfg.deadline:break
                full=len(message)/rate
                duration=min(full,max(0,cfg.deadline-clock))
                count=len(message) if duration>=full else int(np.floor(duration*rate))
                is_full=count==len(message)
                dropped=bool(trace["uniforms"][i,j,a]<trace["drop"][i,j]) if is_full else False
                attempts.append({"number":a+1,"start_s":clock,"bytes":count,"complete_tx":is_full,
                                 "link_drop":dropped,"duration_s":duration})
                emitted+=count;txsec+=duration;clock+=duration
                if not is_full:break
                if not dropped:
                    possible=True;arrivals.append((clock,i,j,z));break
                clock+=.012
            ev={"round":t,"client":i,"endpoint":j,"base_version":int(versions[z]),
                "q":[1,2,4,8,32][action["qids"][z]],"message_bytes":len(message),
                "emitted_bytes":emitted,"rate_bytes_s":float(rate),"attempts":attempts,
                "delivered":False,"latency_s":None,"verify_s":0.,
                "energy":float(training_energy[z]+self.power[i]*txsec)}
            events.append(ev)
        available=np.zeros(12);received={};latencies=[]
        for arrival,i,j,z in sorted(arrivals):
            start=time.perf_counter()
            body=self.channel.open(messages[z])
            observed_verify=time.perf_counter()-start
            verify=self.verify_cost(len(messages[z])-28)
            finish=max(arrival,available[j])+trace["service"][i]+verify
            available[j]=finish
            events[z]["verify_s"]=verify
            events[z]["verify_host_observed_s"]=observed_verify
            if finish<=cfg.deadline:
                events[z]["delivered"]=True;events[z]["latency_s"]=float(finish)
                received[z]=body;latencies.append(float(finish))
                ack=self.channel.seal(struct.pack("<I",1),i,t,int(versions[z]),kind=3)
                assert self.channel.open(ack)==struct.pack("<I",1)
        return received,events,latencies
