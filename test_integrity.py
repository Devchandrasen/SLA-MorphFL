from __future__ import annotations
import unittest
from adaptive_async import ThresholdAgent
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from models import make_model,Layout
from wire import serialize,deserialize,serialize_many,deserialize_many,packed_length,ProtectedChannel,CONTROL_BYTES
from network import Network
from control import Config,Controller
from aggregate import aggregate_group
from learning import Learning,clip_client_gradients

class Integrity(unittest.TestCase):
    def test_gradient_clipping_is_per_client_and_avoids_norm_overflow(self):
        grads={"a":torch.tensor([[3.,4.],[.3,.4],[1e30,1e30]]),"b":torch.zeros(3,1)}
        actual=clip_client_gradients(grads)
        torch.testing.assert_close(actual["a"][0],torch.tensor([.6,.8]))
        torch.testing.assert_close(actual["a"][1],torch.tensor([.3,.4]))
        self.assertTrue(torch.isfinite(actual["a"]).all())
        norm=torch.cat([v.reshape(3,-1) for v in actual.values()],1).double().norm(dim=1)
        self.assertTrue(bool((norm<=1.000001).all()))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA residual staging validation")
    def test_host_residual_staging_matches_device_state(self):
        torch.manual_seed(113)
        gpu=torch.zeros((6,2048),device="cuda");host=gpu.cpu()
        for step in range(4):
            ids=np.array([0,2,3,5]);delta=torch.randn((4,2048),device="cuda")*.01
            old=delta+gpu[ids];new=delta+host[ids].cuda()
            self.assertTrue(torch.equal(old,new))
            delivered=[0,2] if step%2==0 else [1,3]
            gpu[ids]=old
            for j in delivered:
                received=(old[j]*.75).clone()
                gpu[ids[j]]-=received;new[j]-=received
            host[ids]=new.cpu()
            self.assertTrue(torch.equal(gpu,host.cuda()))
    def test_ddqn_replay_and_target_copy(self):
        agent=ThresholdAgent(0)
        before=[p.detach().clone() for p in agent.q.parameters()]
        rng=np.random.default_rng(771)
        for k in range(56):
            state=rng.normal(size=8).astype(np.float32)
            action=agent.choose(state)
            self.assertTrue(0<=action<6)
            agent.observe(state,action,float(k%3-1),state*.9)
        self.assertEqual(agent.updates,25)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,agent.q.parameters())))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(agent.q.parameters(),agent.target.parameters())))
    def test_architectures(self):
        for ds,expected,shape,classes in [("cifar",1147466,(2,3,32,32),10),("wisdm",200582,(2,3,60),6)]:
            m=make_model(ds)
            self.assertEqual(sum(p.numel() for p in m.parameters()),expected)
            self.assertEqual(tuple(m(torch.zeros(shape)).shape),(2,classes))

    def test_packed_wire_roundtrip(self):
        model=make_model("wisdm");layout=Layout(model)
        torch.manual_seed(15);x=torch.randn(layout.size)*.01
        for q in [1,2,4,8,32]:
            payload=serialize(x,layout,q)
            self.assertEqual(len(payload),packed_length(layout,q))
            y=deserialize(payload,layout)
            if q==32:self.assertTrue(torch.equal(x,y))
            else:
                for a,b in zip(layout.offsets[:-1],layout.offsets[1:]):
                    self.assertLessEqual(float((x[a:b]-y[a:b]).square().sum()),
                                         float(x[a:b].square().sum())*1.00001+1e-12)
        x.zero_()
        for q in [1,2,4,8]:
            self.assertTrue(torch.equal(x,deserialize(serialize(x,layout,q),layout)))

    def test_compressor_norm_bounds_on_skewed_inputs(self):
        layout=Layout(make_model("wisdm"))
        x=torch.full((layout.size,),.001)
        for a,b in zip(layout.offsets[:-1],layout.offsets[1:]):
            x[a]=-.1;x[b-1]=.5
        for q in [1,2,4,8]:
            y=deserialize(serialize(x,layout,q),layout)
            self.assertLessEqual(float((x-y).square().sum()),float(x.square().sum())*1.00001)
            self.assertLessEqual(float(y.square().sum()),float(x.square().sum())*1.00001)

    def test_protection_and_nonce_domains(self):
        from cryptography.exceptions import InvalidTag
        channel=ProtectedChannel("test")
        data=b"example"
        msg=channel.seal(data,0,0,0,kind=0)
        control=channel.seal(data,0,0,0,kind=1)
        self.assertNotEqual(msg[:12],control[:12])
        self.assertEqual(channel.open(msg),data);self.assertEqual(channel.open(control),data)
        with self.assertRaises(ValueError):channel.open(msg)
        altered=bytearray(channel.seal(data,1,0,0));altered[-1]^=1
        with self.assertRaises(InvalidTag):channel.open(bytes(altered))
        self.assertEqual(len(msg)-len(data),28)

    def test_batched_codec_is_byte_identical(self):
        device="cuda" if torch.cuda.is_available() else "cpu"
        layout=Layout(make_model("wisdm"))
        torch.manual_seed(114)
        x=torch.randn((4,layout.size),device=device)
        qs=[1,2,4,8]
        batched=serialize_many(x,layout,qs)
        serial=[serialize(x[i],layout,q) for i,q in enumerate(qs)]
        self.assertTrue(all(a==b for a,b in zip(batched,serial)),"Batched wire bytes differ from reference")
        y=deserialize_many(batched,layout,device)
        expected=torch.stack([deserialize(p,layout,device) for p in serial])
        self.assertTrue(torch.equal(y,expected))
        native=serialize_many(x,layout,[32]*4)
        self.assertTrue(torch.equal(deserialize_many(native,layout,device),x))

    def test_partial_byte_accounting(self):
        cfg=Config()
        profile=[{"payload_bytes":0,"decrypt_median_s":0},{"payload_bytes":10000000,"decrypt_median_s":0}]
        net=Network(cfg,"partial",profile)
        trace=net.trace(0);trace["rates"][:]=100;trace["drop"][:]=0
        action={"ids":np.array([0]),"assign":np.array([0]),"qids":np.array([0])}
        msg=net.channel.seal(bytes(100),0,0,0)
        recv,events,lat=net.deliver(action,[msg],trace,0,np.array([1.]),np.array([0]))
        self.assertEqual(recv,{})
        self.assertEqual(events[0]["emitted_bytes"],35)
        self.assertAlmostEqual(events[0]["energy"],1+net.power[0]*.35)
        self.assertFalse(events[0]["attempts"][0]["complete_tx"])

    def test_controller_no_future_randomness(self):
        cfg=Config();layout=Layout(make_model("cifar"))
        learn=SimpleNamespace(n=np.full(600,50),layout=layout,classes=10,hist=np.ones((600,10)))
        ctrl=Controller(cfg,learn)
        profile=[{"payload_bytes":0,"decrypt_median_s":.00001},{"payload_bytes":10000000,"decrypt_median_s":.00001}]
        net=Network(cfg,"causality",profile)
        trace=net.trace(0);epochs=np.ones(600,dtype=int)
        a,b=ctrl.choose(trace,epochs,0)
        self.assertIsNotNone(a)
        trace2=dict(trace);trace2["uniforms"]=1-trace["uniforms"];trace2["service"]=trace["service"]*100
        aa,bb=ctrl.choose(trace2,epochs,0)
        self.assertTrue(np.array_equal(a["ids"],aa["ids"]))
        self.assertTrue(np.array_equal(a["qids"],aa["qids"]))
        self.assertEqual(b,bb)
        self.assertLessEqual(a["reserved_bytes"],cfg.budget)
        low=dict(trace);low["rates"]=np.full((600,12),1000.)
        self.assertIsNone(ctrl.choose(low,epochs,0)[0])

    def test_hierarchical_weights_and_filter(self):
        ids=np.array([0,1,2,3]);n=np.array([20,30,40,50])
        x=torch.tensor([[1.,1.],[1.1,1.1],[1.2,1.2],[100.,100.]])
        v,z,keep,f=aggregate_group(x,ids,n,"proposed",.25)
        self.assertNotIn(3,keep);self.assertLess(float(v.max()),1.21)
        a,za,_,_=aggregate_group(x[:2],ids[:2],n,"mean")
        b,zb,_,_=aggregate_group(x[2:],ids[2:],n,"mean")
        hierarchical=(za*a+zb*b)/(za+zb)
        flat=(x*torch.tensor(n)[:,None]).sum(0)/sum(n)
        self.assertTrue(torch.allclose(hierarchical,flat))
        _,_,_,fallback=aggregate_group(x[:3],ids[:3],n,"krum")
        self.assertTrue(fallback)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA training validation")
    def test_vectorized_sgd_matches_serial(self):
        # Compare optimizer semantics in full float32. Production allows TF32
        # kernels, whose grouped and ungrouped convolution roundoff can differ.
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        torch.set_num_threads(2);torch.manual_seed(77)
        obj=object.__new__(Learning)
        obj.dataset="cifar";obj.seed=0;obj.device="cuda";obj.batch_clients=2;obj.classes=10
        obj.x=torch.randint(0,255,(100,3,32,32),device="cuda",dtype=torch.uint8)
        obj.y=torch.arange(100,device="cuda")%10
        obj.clients=[np.arange(21),np.arange(21,100)]
        obj.n=np.array([21,79]);obj.mean=torch.zeros((1,3,1,1),device="cuda")
        obj.std=torch.ones((1,3,1,1),device="cuda")
        model=make_model("cifar");obj.layout=Layout(model);obj.model=make_model("cifar").to("meta")
        from torch.func import vmap,grad_and_value
        obj.loss_name="ce";obj.cfg=Config();obj.class_weights=torch.ones(10,device="cuda")
        obj.hist_tensor=torch.stack([torch.bincount(obj.y[torch.tensor(c,device="cuda")],minlength=10) for c in obj.clients]).float()
        obj.grad_loss=vmap(grad_and_value(obj.loss),in_dims=(0,0,0,0,0,0));obj.batch_loss=vmap(obj.ce_loss,in_dims=(0,0,0,0))
        obj.batch_features=vmap(obj.features_and_logits,in_dims=(0,0))
        initial=obj.layout.flat(dict(model.named_parameters())).detach().cuda()
        ids=np.array([0,1]);epochs=np.array([2,1]);bad=np.zeros(2,bool)
        delta,utility,_=obj.train(ids,initial[None,:].repeat(2,1),0,epochs,bad)
        for j in range(2):
            serial=make_model("cifar").cuda()
            serial.load_state_dict(obj.layout.unflat(initial))
            optimizer=torch.optim.SGD(serial.parameters(),lr=.01,momentum=.9,weight_decay=5e-4)
            ix,ys,mask=obj.make_batches([j],0,[epochs[j]],bad)
            for s in range(len(ix)):
                optimizer.zero_grad()
                loss=(F.cross_entropy(serial(obj.features(ix[s,0])),ys[s,0],reduction="none")*mask[s,0]).sum()/mask[s,0].sum()
                loss.backward();torch.nn.utils.clip_grad_norm_(serial.parameters(),1.);optimizer.step()
            expected=obj.layout.flat(dict(serial.named_parameters())).detach()-initial
            self.assertTrue(torch.allclose(expected,delta[j],atol=3e-6,rtol=2e-3),float((expected-delta[j]).abs().max()))
        self.assertTrue(np.all((utility>=0)&(utility<=1)))

if __name__=="__main__":unittest.main(verbosity=2)
