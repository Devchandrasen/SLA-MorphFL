"""Independent checks of coverage selection, masked objectives and new baselines."""
import unittest
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call,grad
from control import Config,Controller
from models import make_model,Layout
from learning import Learning
from network import Network
from wire import WIRE_OVERHEAD,CONTROL_BYTES

class CoverageTests(unittest.TestCase):
    def test_registration_includes_every_histogram_and_has_exact_wire_length(self):
        cfg=Config(dataset="wisdm",method="coverage")
        layout=Layout(make_model("wisdm"))
        hist=np.tile(np.arange(1,7),(600,1))
        learn=SimpleNamespace(n=hist.sum(1),classes=6,hist=hist,layout=layout)
        c=Controller(cfg,learn)
        profile=[dict(payload_bytes=0,decrypt_median_s=0),dict(payload_bytes=10000000,decrypt_median_s=.001)]
        net=Network(cfg,"test-registration",profile)
        trace=net.trace(0);epochs=np.ones(600,dtype=int)
        actual=net.telemetry(trace,c,epochs,0,np.zeros(600,dtype=int))
        expected=int(trace["available"].sum())*CONTROL_BYTES+600*(6*4+WIRE_OVERHEAD)
        self.assertEqual(actual,expected)
        _,predicted=c.choose(trace,epochs,0)
        self.assertEqual(actual,predicted)

    def test_energy_debits_diagnostic_and_feature_passes(self):
        n=np.array([15,65]);epochs=np.array([1,3])
        np.testing.assert_allclose(Config().training_energy(n,epochs),[.1,.44])
        np.testing.assert_allclose(Config(loss_name="fedlf").training_energy(n,epochs),[.12,.48])

    def test_weighted_objective_matches_explicit_cross_entropy(self):
        learn=Learning.__new__(Learning);learn.model=make_model("wisdm")
        learn.classes=6;learn.loss_name="ce";learn.cfg=Config()
        learn.class_weights=torch.tensor([1.,2.,3.,4.,5.,6.])
        params=dict(learn.model.named_parameters())
        x=torch.randn(4,3,60);y=torch.tensor([0,1,4,5]);mask=torch.tensor([1.,1.,1.,0.])
        actual=learn.loss(params,x,y,mask,torch.ones(6),torch.zeros(6,256))
        logits=functional_call(learn.model,params,(x,))
        expected=(F.cross_entropy(logits,y,reduction="none")*learn.class_weights[y]*mask).sum()/3
        torch.testing.assert_close(actual,expected)

    def test_fedlc_changes_logits_by_inverse_fourth_root_counts(self):
        learn=Learning.__new__(Learning);learn.model=make_model("wisdm")
        learn.classes=6;learn.loss_name="fedlc";learn.cfg=Config(logit_tau=.7)
        learn.class_weights=torch.ones(6)
        params=dict(learn.model.named_parameters());x=torch.randn(3,3,60)
        y=torch.tensor([0,1,5]);mask=torch.ones(3);counts=torch.tensor([16.,0.,1.,81.,256.,625.])
        actual=learn.loss(params,x,y,mask,counts,torch.zeros(6,256))
        expected=F.cross_entropy(learn.model(x)-.7*counts.clamp_min(1).pow(-.25),y)
        torch.testing.assert_close(actual,expected)

    def test_fedlf_masking_and_gradients_are_finite(self):
        learn=Learning.__new__(Learning);learn.model=make_model("wisdm")
        learn.classes=6;learn.loss_name="fedlf";learn.cfg=Config(loss_name="fedlf")
        learn.class_weights=torch.ones(6)
        params=dict(learn.model.named_parameters());x=torch.randn(4,3,60)
        y=torch.tensor([0,1,2,3]);mask=torch.tensor([1.,1.,0.,0.])
        counts=torch.tensor([1.,2.,0.,0.,0.,0.]);centres=torch.rand(6,256)
        value=learn.loss(params,x,y,mask,counts,centres)
        altered=x.clone();altered[2:]=1000
        self.assertTrue(torch.isfinite(value))
        torch.testing.assert_close(value,learn.loss(params,altered,y,mask,counts,centres))
        grads=grad(learn.loss)(params,x,y,mask,counts,centres)
        self.assertTrue(all(torch.isfinite(t).all() for t in grads.values()))

    def test_fedacg_lookahead_recurrence_equals_model_displacement(self):
        model=torch.tensor([1.,2.]);velocity=torch.tensor([.2,-.3]);delta=torch.tensor([.4,.1])
        old=model.clone();sending=model+.85*velocity
        velocity=.85*velocity+delta;model=model+velocity
        torch.testing.assert_close(model,sending+delta)
        torch.testing.assert_close(velocity,model-old)

if __name__=="__main__":unittest.main()
