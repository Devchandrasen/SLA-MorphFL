"""Verify the 100 admission cases against the source and split digests. No GPU needed."""
from pathlib import Path
import json,hashlib,ast
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    if not __debug__:raise RuntimeError("Run without -O")
    for record in ('LOCK.json','scheduler_lock.json'):
        for n,h in read(ROOT/record).items():
            if not n.startswith("data/"):assert sha(ROOT/n)==h,n
    code=ast.parse((ROOT/'study.py').read_text())
    files=next(ast.literal_eval(node.value) for node in code.body if isinstance(node,ast.Assign) and getattr(node.targets[0],'id','')=='CODE_FILES')
    h=hashlib.sha256()
    for name in files:h.update(name.encode()+b"\0"+(ROOT/name).read_bytes())
    plan=read(ROOT/'manifest.json');cfgdir=ROOT.parent/'config'
    assert plan['code_sha256']==h.hexdigest()=='f767efdf9686359985bdd7d08acfc7d9ccd927fbce61abbf81fa9c0b997ffd89'
    splits=read(cfgdir/'v9_data_audit.json')['split_sha256']
    reference={c['run_id']:c['config'] for c in read(ROOT.parent/'completion/v9_final_manifest.json')['cases']}
    cases=plan['cases']
    assert len(set(c['run_id'] for c in cases))==len(cases)==100
    assert Counter(c['arm'] for c in cases)==dict(standard=40,congested=30,age=30)
    for c in cases:
        cfg=c['config'];s=cfg['seed'];name=f"{cfg['dataset']}_split_{s}.json"
        assert 60<=s<=69 and cfg['rounds']==120 and cfg['method']=='coverage'
        assert all(cfg[k]==v for k,v in reference[c['parent']].items())
        rec=dict(config=cfg,split=splits[name],code=h.hexdigest(),data=sha(cfgdir/'data_audit.json'),
                 security=sha(ROOT/'security_profile.json'),validation=None)
        assert hashlib.sha256(json.dumps(rec,sort_keys=True).encode()).hexdigest()[:20]==c['run_id']
        assert (cfg['capacity']==3)==cfg['congested']==(c['arm']=='congested')
        assert cfg['age_bonus']==(.5 if c['arm']=='age' else .05)
    print('Validated the source, scheduler, parent configurations and 100 admission run identifiers.')
if __name__=='__main__':verify()
