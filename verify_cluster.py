"""Fresh GPU re-evaluation of 40 predeclared final checkpoints."""
from pathlib import Path
import gc,json
import torch
from control import Config
from learning import Learning
from checkpoint_io import load_checkpoint
from analyze import sha,dump

ROOT=Path(__file__).resolve().parent

def verify():
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=True
    torch.use_deterministic_algorithms(True)
    manifest=json.loads((ROOT/"study_manifest.json").read_text())
    if any(not (ROOT/"results"/c["run_id"]/"DONE").exists() for c in manifest["cases"]):
        raise RuntimeError("Full final study is incomplete")
    names={"coverage","nocoverage","fedavg_qr","fedcbs_qr","fedcbs_acg_qr","fedacg_qr"}
    selected=[c for c in manifest["cases"] if "primary" in c["groups"] and c["config"]["seed"]==40 and c["config"]["method"] in names]
    selected.extend(c for c in manifest["cases"] if "subject_partitions" in c["groups"] and c["config"]["seed"]==40
                    and c["config"]["split_id"] in {1,5} and c["config"]["method"] in {"coverage","fedacg_qr"})
    if len(selected)!=40:raise RuntimeError("Unexpected verification cohort size")
    rows=[]
    for c in selected:
        cfg=Config(**c["config"]);folder=ROOT/"results"/c["run_id"]
        path=folder/"checkpoint_120.pt";saved=load_checkpoint(path,map_location="cpu")
        learning=Learning(cfg.dataset,cfg.seed,"cuda",cfg.alpha,cfg.batch_clients,cfg.lr,cfg=cfg)
        actual=learning.evaluate(saved["vector"].cuda(),"test")
        if actual["confusion"]!=saved["test"]["confusion"]:
            raise RuntimeError("Checkpoint confusion mismatch: "+c["run_id"])
        difference=abs(actual["loss"]-saved["test"]["loss"])
        if difference>1e-5:raise RuntimeError("Checkpoint loss mismatch")
        rows.append(dict(run_id=c["run_id"],checkpoint_sha256=sha(path),confusion_matches=True,loss_absolute_difference=difference))
        del saved,learning
        gc.collect();torch.cuda.empty_cache()
    dump(ROOT/"analysis"/"checkpoint_spotcheck.json",dict(n=40,records=rows,all_confusions_match=True,
         selection="Seed 40, six primary methods, three datasets, clean and attacked, plus two methods on subject partitions 1 and 5",
         gpu=torch.cuda.get_device_name(0),torch=torch.__version__))
    print("CHECKPOINT_VERIFICATION_COMPLETE",len(rows),flush=True)

if __name__=="__main__":verify()
