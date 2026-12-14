"""Regression checks for a known empty-prefix failure and its feasibility witness."""
from types import SimpleNamespace
from dataclasses import replace,asdict
from pathlib import Path
import importlib.util,json,sys
import numpy as np
from control import Config,Controller

def fixture():
    n=np.r_[np.full(400,10000),np.full(200,40)]
    hist=np.zeros((600,6),int)
    hist[np.arange(600),np.arange(600)%6]=n
    layout=SimpleNamespace(shapes=[(6,)],ranks=[1],numels=[6])
    # The serializer layout records shapes and individual tensor lengths.
    from models import Layout
    import torch
    layout=Layout(torch.nn.Linear(2,2))
    learn=SimpleNamespace(n=n,hist=hist,classes=6,layout=layout)
    trace=dict(available=np.ones(600,bool),rates=np.full((600,12),8e6),
               power=np.ones(600),verify_cost=lambda _:0.,round=0)
    return learn,trace,np.ones(600,dtype=int)

def run():
    (Path(__file__).resolve().parent/'analysis').mkdir(exist_ok=True)
    learn,trace,epochs=fixture();cfg=Config(dataset='wisdm',method='coverage',energy=12.,loss_name='fedacg')
    original=Controller(cfg,learn);action,_=original.choose(trace,epochs,0)
    assert action is None,'Fixture must reproduce the empty resource-blind prefix search'
    fixed=Controller(replace(cfg,energy_completion=True),learn);action,_=fixed.choose(trace,epochs,0)
    assert action is not None and len(action['ids'])==cfg.kmin
    assert np.all(action['ids']>=400) and action['predicted_energy']<=cfg.energy
    assert np.bincount(action['assign'],minlength=12).max()<=15
    assert action['energy_completion_used'] and action['predicted_delivery']>=.9
    # No feasible volume if only one endpoint can receive any complete update.
    constrained=dict(trace,rates=np.full((600,12),100.));constrained['rates'][:,0]=8e6
    assert Controller(replace(cfg,energy_completion=True),learn).energy_feasible_completion(np.arange(600),constrained,epochs) is None
    impossible=SimpleNamespace(**vars(learn));impossible.n=np.full(600,10000)
    impossible.hist=learn.hist.copy();impossible.hist[:]=0;impossible.hist[:,0]=10000
    assert Controller(replace(cfg,energy_completion=True),impossible).energy_feasible_completion(np.arange(600),trace,epochs) is None
    assert Controller(replace(cfg,energy_completion=True,budget=100.),learn).energy_feasible_completion(np.arange(600),trace,epochs) is None
    # The disabled extension remains action-equivalent to the preserved v8 code.
    path=Path(__file__).resolve().parent.parent/'control.py'
    spec=importlib.util.spec_from_file_location('frozen_control_for_test',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    for seed in range(5):
        rng=np.random.default_rng(seed);tr=dict(trace,rates=rng.uniform(1e6,20e6,(600,12)))
        c=replace(cfg,energy=5000.,coverage_strength=.5)
        a,_=Controller(c,learn).choose(tr,epochs,0)
        old=module.Config(**{k:v for k,v in asdict(c).items() if k in module.Config.__dataclass_fields__})
        b,_=module.Controller(old,learn).choose(tr,epochs,0)
        assert (a is None)==(b is None)
        if a is not None:
            for key in ['ids','assign','qids']:assert np.array_equal(a[key],b[key]),key
            assert abs(a['score']-b['score'])<1e-12
    # Comparator changes only the registered target criterion in the same controller.
    c=replace(cfg,method='targetmatch',coverage_rule='quadratic',coverage_strength=.5,energy_completion=True)
    a,_=Controller(c,learn).choose(trace,epochs,0)
    assert a is not None and a['predicted_energy']<=c.energy
    result=dict(status='passed',checks=['known_empty_prefix_reproduced','feasible_low_energy_matching',
                'endpoint_capacity_infeasibility','true_energy_infeasibility','byte_infeasibility',
                'five_disabled_extension_regressions','quadratic_target_comparator'])
    (Path(__file__).resolve().parent/'analysis/COMPLETION_TESTS.json').write_text(json.dumps(result,indent=2)+'\n')
    print('COMPLETION_TESTS_PASSED',flush=True)

if __name__=='__main__':run()
