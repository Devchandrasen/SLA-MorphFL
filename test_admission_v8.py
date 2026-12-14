"""Checks tied to the low-rate failure, QCID sampler and charged link telemetry."""
from types import SimpleNamespace
import unittest
import numpy as np
from control import Config,Controller
from models import make_model,Layout
from network import Network
from sampling import qcid,fedcbs_order
from wire import CONTROL_BYTES,WIRE_OVERHEAD

def fixture(cfg):
    hist=np.tile(np.arange(1,11) if cfg.dataset=='cifar' else np.arange(1,7),(600,1))
    learn=SimpleNamespace(n=hist.sum(1),classes=hist.shape[1],hist=hist,layout=Layout(make_model(cfg.dataset)))
    c=Controller(cfg,learn)
    net=Network(cfg,'admission-test',[dict(payload_bytes=0,decrypt_median_s=0.),dict(payload_bytes=10000000,decrypt_median_s=.001)])
    return c,net

class AdmissionTests(unittest.TestCase):
    def test_success_probability_counts_only_attempts_that_fit(self):
        c,net=fixture(Config(dataset='cifar',method='coverage',rate=1.))
        trace=net.trace(0);ids=np.array([0]);assign=np.array([0]);epochs=np.ones(600,dtype=int)
        trace['rates'][0,0]=c.lengths[0]/.15
        p,_,_=c.predictions(ids,assign,np.zeros(1,int),trace,epochs[ids],np.zeros(12,int))
        self.assertAlmostEqual(float(p[0]),1-.06**2)
        c.cfg.legacy_admission=True
        old,_,_=c.predictions(ids,assign,np.zeros(1,int),trace,epochs[ids],np.zeros(12,int))
        self.assertEqual(float(old[0]),0.)

    def test_one_megabyte_link_admits_service_without_future_drop_outcomes(self):
        c,net=fixture(Config(dataset='cifar',method='coverage',rate=1.,coverage_strength=.5))
        trace=net.trace(0);epochs=np.ones(600,dtype=int)
        action,_=c.choose(trace,epochs,0)
        self.assertIsNotNone(action);self.assertGreaterEqual(len(action['ids']),30)
        # Decisions must not look at realised drops or service draws.
        c2,_=fixture(c.cfg);trace['uniforms'][:]=0.;trace['service'][:]=1000
        alternate,_=c2.choose(trace,epochs,0)
        np.testing.assert_array_equal(action['ids'],alternate['ids'])
        np.testing.assert_array_equal(action['assign'],alternate['assign'])

    def test_physically_impossible_link_remains_empty(self):
        c,net=fixture(Config(dataset='cifar',method='coverage',rate=.1,coverage_strength=.5))
        action,_=c.choose(net.trace(0),np.ones(600,dtype=int),0)
        self.assertIsNone(action)

    def test_qcid_matches_explicit_pooled_counts(self):
        hist=np.array([[8,2],[1,9],[6,4]],float)
        self.assertAlmostEqual(float(qcid(hist.sum(0))[0]),np.sum((hist.sum(0)/30-.5)**2))

    def test_fedcbs_samples_without_replacement_and_is_seed_reproducible(self):
        hist=np.tile(np.eye(6)*20,(100,1)).astype(int);eligible=np.arange(600)
        a=fedcbs_order(hist,eligible,np.ones(600),5,42,60)
        b=fedcbs_order(hist,eligible,np.ones(600),5,42,60)
        np.testing.assert_array_equal(a,b);self.assertEqual(len(set(a)),600)
        self.assertTrue(np.isfinite(qcid(hist[a[:60]].sum(0))).all())

    def test_rate_feedback_is_present_and_charged(self):
        c,net=fixture(Config(dataset='wisdm',method='coverage'))
        trace=net.trace(0);epochs=np.ones(600,dtype=int)
        amount=net.telemetry(trace,c,epochs,0,np.zeros(600,dtype=int))
        self.assertEqual(CONTROL_BYTES,36+12*4+28)
        self.assertEqual(amount,int(trace['available'].sum())*CONTROL_BYTES+600*(6*4+WIRE_OVERHEAD))
        _,predicted=c.choose(trace,epochs,0);self.assertEqual(amount,predicted)

if __name__=='__main__':unittest.main()
