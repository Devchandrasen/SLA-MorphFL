"""Fresh GPU evaluation of the prespecified 20 final checkpoints."""
from pathlib import Path
import gc,json
import torch
from control import Config
from learning import Learning
from checkpoint_io import load_checkpoint
from audit import sha,dump

ROOT=Path(__file__).resolve().parent
def verify():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    torch.use_deterministic_algorithms(True)
    manifest=json.loads((ROOT/'manifest.json').read_text())
    cohort=[c for c in manifest['cases'] if c['config']['seed'] in (60,69)]
    assert len(cohort)==20
    checks=[]
    for c in cohort:
        cfg=Config(**c['config']);path=ROOT/'results'/c['run_id']/'checkpoint_120.pt'
        saved=load_checkpoint(path,map_location='cpu')
        learn=Learning(cfg.dataset,cfg.seed,'cuda',cfg.alpha,cfg.batch_clients,cfg.lr,cfg=cfg)
        actual=learn.evaluate(saved['vector'].cuda(),'test')
        assert actual['confusion']==saved['test']['confusion'],c['run_id']
        delta=abs(actual['loss']-saved['test']['loss']);assert delta<=1e-5
        checks.append(dict(run_id=c['run_id'],checkpoint_sha256=sha(path),confusion_matches=True,loss_difference=delta))
        del learn,saved;gc.collect();torch.cuda.empty_cache()
    dump(ROOT/'analysis/FRESH_CHECKPOINT_CHECK.json',dict(status='passed',n=20,checks=checks,
        gpu=torch.cuda.get_device_name(0),torch=torch.__version__))
    print('FRESH_CHECKPOINT_CHECK_PASSED',20,flush=True)

if __name__=='__main__':verify()
