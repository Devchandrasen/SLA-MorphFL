from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
from pathlib import Path
import argparse
import gc
import json
import time
import traceback
import shutil
import torch
from study import run,code_hash,savejson,run_id
from control import Config

ROOT=Path(__file__).resolve().parent

def work(identity,stagger=0,sweep=0):
    if stagger:time.sleep(stagger)
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("SLA_GPU_MEMORY_FRACTION","0.1")),0)
    manifest=json.loads((ROOT/os.environ.get("SLA_MANIFEST","v9_final_manifest.json")).read_text())
    if code_hash()!=manifest["code_sha256"]:raise RuntimeError("Frozen source changed")
    validation=manifest.get("purpose")=="validation_only"
    runs=ROOT/("validation_results" if validation else "results");runs.mkdir(exist_ok=True)
    claims=ROOT/("validation_claims" if validation else "claims");claims.mkdir(exist_ok=True)
    counts={"completed":0,"failed":0,"identity":identity,"sweep":sweep}
    for case in manifest["cases"]:
        rid=case["run_id"];folder=runs/rid
        if run_id(Config(**case["config"])) != rid:
            raise RuntimeError("Input identity changed. Run verify_release.py --prepared from the repository root.")
        if (folder/"DONE").exists() or (folder/"FAILED.json").exists():continue
        claim=claims/rid
        try:claim.mkdir()
        except FileExistsError:continue
        (claim/"owner").write_text(identity,encoding="utf-8")
        try:
            if (folder/"INFRASTRUCTURE_ERROR.json").exists():
                archive=ROOT/"infrastructure_retries"/(rid+"_"+str(time.time_ns()))
                if not folder.resolve().is_relative_to(ROOT) or not archive.resolve().is_relative_to(ROOT):
                    raise RuntimeError("Retry archive escaped experiment workspace")
                archive.parent.mkdir(exist_ok=True);shutil.move(str(folder),str(archive))
            if code_hash()!=manifest["code_sha256"]:raise RuntimeError("Frozen source changed during execution")
            print(json.dumps({"starting":rid,"identity":identity,"config":case["config"]}),flush=True)
            run(Config(**case["config"]),folder)
            counts["completed"]+=1
        except Exception as e:
            folder.mkdir(exist_ok=True)
            infrastructure=isinstance(e,torch.OutOfMemoryError)
            savejson(folder/("INFRASTRUCTURE_ERROR.json" if infrastructure else "FAILED.json"),{"run_id":rid,"config":case["config"],
                    "error":type(e).__name__+": "+str(e),"traceback":traceback.format_exc()})
            print(traceback.format_exc(),flush=True);counts["failed"]+=1
            if infrastructure:raise RuntimeError("GPU memory exhausted; stop this worker before claiming more cases") from e
        finally:
            (claim/"owner").unlink();claim.rmdir()
            gc.collect();torch.cuda.empty_cache()
            savejson(ROOT/("worker_"+identity+".json"),counts)
        if counts["failed"]>=2 and not validation:raise RuntimeError("Two run failures; stop worker for diagnosis")
    print(json.dumps({"worker_finished":counts}),flush=True)
    pending=[c for c in manifest["cases"] if not (runs/c["run_id"]/"DONE").exists()
             and not (runs/c["run_id"]/"FAILED.json").exists() and not (claims/c["run_id"]).exists()]
    if pending and sweep<2:
        return work(identity,0,sweep+1)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--identity",required=True);p.add_argument("--stagger",type=float,default=0)
    a=p.parse_args();work(a.identity,a.stagger)
