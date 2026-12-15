"""HiFL-JS-DDQN: explicitly documented common-testbed adaptation of HiFlash."""
from __future__ import annotations
from collections import deque
import numpy as np
import torch
from torch import nn

class ThresholdAgent:
    def __init__(self,seed):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(74000+seed)
            self.q=nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,6))
            self.target=nn.Sequential(nn.Linear(8,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU(),nn.Linear(64,6))
        self.target.load_state_dict(self.q.state_dict())
        self.optim=torch.optim.Adam(self.q.parameters(),lr=.001)
        self.memory=deque(maxlen=5000)
        self.rng=np.random.default_rng(93000+seed);self.updates=0;self.decisions=0
    def choose(self,state):
        epsilon=max(.05,.2*.995**self.decisions);self.decisions+=1
        if self.rng.random()<epsilon:return int(self.rng.integers(6))
        with torch.no_grad():return int(self.q(torch.tensor(state,dtype=torch.float32)).argmax())
    def observe(self,state,action,reward,next_state):
        self.memory.append((state,action,reward,next_state))
        if len(self.memory)<32:return
        idx=self.rng.choice(len(self.memory),32,replace=False)
        samples=[self.memory[i] for i in idx]
        s=torch.tensor(np.stack([x[0] for x in samples]),dtype=torch.float32)
        a=torch.tensor([x[1] for x in samples],dtype=torch.long)
        r=torch.tensor([x[2] for x in samples],dtype=torch.float32)
        ns=torch.tensor(np.stack([x[3] for x in samples]),dtype=torch.float32)
        with torch.no_grad():
            action=self.q(ns).argmax(1)
            target=r+.95*self.target(ns).gather(1,action[:,None]).squeeze(1)
        loss=(self.q(s).gather(1,a[:,None]).squeeze(1)-target).square().mean()
        self.optim.zero_grad();loss.backward();self.optim.step()
        self.updates+=1
        if self.updates%25==0:self.target.load_state_dict(self.q.state_dict())
