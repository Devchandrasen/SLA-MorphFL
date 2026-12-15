from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1=nn.Conv2d(3,32,3,padding=1)
        self.c2=nn.Conv2d(32,64,3,padding=1)
        self.c3=nn.Conv2d(64,128,3,padding=1)
        self.f1=nn.Linear(2048,512);self.f2=nn.Linear(512,10)
    def forward(self,x,return_features=False):
        x=F.max_pool2d(F.relu(self.c1(x)),2)
        x=F.max_pool2d(F.relu(self.c2(x)),2)
        x=F.max_pool2d(F.relu(self.c3(x)),2)
        features=F.relu(self.f1(x.flatten(1)))
        logits=self.f2(features)
        return (features,logits) if return_features else logits

class HAR1D(nn.Module):
    def __init__(self,input_length=60):
        super().__init__()
        self.c1=nn.Conv1d(3,64,10)
        self.c2=nn.Conv1d(64,128,5,padding=2)
        self.c3=nn.Conv1d(128,64,5,padding=2)
        self.f1=nn.Linear(64*(input_length//8),256);self.f2=nn.Linear(256,6)
    def forward(self,x,return_features=False):
        x=F.max_pool1d(F.relu(self.c1(F.pad(x,(4,5)))),2)
        x=F.max_pool1d(F.relu(self.c2(x)),2)
        x=F.max_pool1d(F.relu(self.c3(x)),2)
        features=F.relu(self.f1(x.flatten(1)))
        logits=self.f2(features)
        return (features,logits) if return_features else logits

def make_model(dataset):
    return SmallCNN() if dataset=="cifar" else HAR1D(input_length=128 if dataset=='ucihar' else 60)

class Layout:
    def __init__(self,model):
        self.names=[];self.shapes=[];self.offsets=[0]
        for k,v in model.named_parameters():
            self.names.append(k);self.shapes.append(tuple(v.shape));self.offsets.append(self.offsets[-1]+v.numel())
        self.size=self.offsets[-1]
    def flat(self,params):
        return torch.cat([params[k].reshape(-1) for k in self.names])
    def unflat(self,vector):
        return {k:vector[a:b].view(shape) for k,shape,a,b in zip(self.names,self.shapes,self.offsets[:-1],self.offsets[1:])}
    def batched(self,vectors):
        return {k:vectors[:,a:b].reshape(len(vectors),*shape) for k,shape,a,b in zip(self.names,self.shapes,self.offsets[:-1],self.offsets[1:])}
