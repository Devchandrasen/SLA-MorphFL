"""Replay recorded initial states and find conservative feasibility witnesses."""
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace
import hashlib,importlib.util,json,sys
import numpy as np
from control import Config,Controller
from models import Layout,make_model
from network import Network

ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent
def run():
    baseline=json.loads((ROOT/'V8_SOURCE_BASELINE.json').read_text())
    for name,expected in baseline['files'].items():
        assert hashlib.sha256((OLD/name).read_bytes()).hexdigest()==expected,name
    spec=importlib.util.spec_from_file_location('v8_control_diagnostic',OLD/'control.py')
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    manifest=json.loads((OLD/'study_manifest.json').read_text());rows=[]
    for case in manifest['cases']:
        c=case['config']
        if not (c['dataset']=='cifar' and c['method']=='coverage' and c['energy']==12. and 'energy_budget' in case['groups']):continue
        split=OLD/'data/prepared'/f"cifar_split_{c['seed']}.json"
        record=json.loads(split.read_text());labels=np.load(OLD/'data/prepared/cifar_y.npy')
        hist=np.stack([np.bincount(labels[a],minlength=10) for a in record['clients']])
        learn=SimpleNamespace(n=hist.sum(1),hist=hist,classes=10,layout=Layout(make_model('cifar')))
        old_cfg=module.Config(**c);cfg=Config(**c)
        trace=Network(cfg,'initial_state_diagnosis').trace(0)
        epochs=np.random.default_rng(np.random.SeedSequence([cfg.seed,0,33417])).integers(1,4,600)
        original,_=module.Controller(old_cfg,learn).choose(trace,epochs,0)
        disabled=Controller(cfg,learn);replay,_=disabled.choose(trace,epochs,0)
        assert (original is None)==(replay is None)
        if original is not None:
            for key in ['ids','assign','qids']:assert np.array_equal(original[key],replay[key])
        first=json.loads((OLD/'results'/case['run_id']/'rounds.jsonl').read_text().splitlines()[0])
        assert first['selected']==(len(original['ids']) if original is not None else 0)
        fixed=Controller(replace(cfg,energy_completion=True),learn);action,_=fixed.choose(trace,epochs,0)
        rows.append(dict(run_id=case['run_id'],seed=cfg.seed,round=0,
            split_sha256=hashlib.sha256(split.read_bytes()).hexdigest(),
            original_selected=first['selected'],prefix_diagnostics=disabled.last_decision,
            fixed_selected=len(action['ids']) if action is not None else 0,
            completion_diagnostics=fixed.last_decision,
            predicted_energy=action['predicted_energy'] if action is not None else None,
            predicted_delivery=action['predicted_delivery'] if action is not None else None,
            witness_ids=action['ids'].tolist() if action is not None else [],
            witness_assign=action['assign'].tolist() if action is not None else []))
    assert len(rows)==5
    result=dict(status='passed',scope='Exact initial-state replay for five preserved CIFAR 12 J runs. No reconstruction of unrecorded later controller states.',
        explanation='The ordinary and link-only recovery prefixes can contain energetically expensive clients while a different K_min subset is feasible. Empty actions do not build an energy backlog, so the energy penalty cannot by itself resolve persistent exclusion of lower-energy alternatives.',
        recorded_initial_states=len(rows),missed_feasible_initial_states=sum(r['original_selected']==0 and r['fixed_selected']>=30 for r in rows),cases=rows)
    (ROOT/'analysis/LOW_ENERGY_DIAGNOSIS.json').write_text(json.dumps(result,indent=2)+'\n')
    print('LOW_ENERGY_INITIAL_STATE_DIAGNOSIS',result['missed_feasible_initial_states'],'of',len(rows),flush=True)

if __name__=='__main__':run()
