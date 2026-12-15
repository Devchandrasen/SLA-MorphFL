"""Select one device for a job that requests exactly one PBS GPU.

Honour scheduler device bindings first. This site's count-only PBS setup may
omit them and already multiplexes its physical cards. In that case select
the device with most free memory, with an atomic account-wide node/device
claim to keep these allocated jobs separate. Workers cap their combined
memory at 4.5 per cent per worker.
"""
from pathlib import Path
import csv,json,os,platform,subprocess,sys,time

ROOT=Path(__file__).resolve().parent
def select():
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
    if visible and visible not in ['NoDevFiles','-1']:
        return visible.split(',')[0],None,'PBS CUDA_VISIBLE_DEVICES'
    gpu_file=os.environ.get('PBS_GPUFILE')
    if gpu_file and Path(gpu_file).is_file():
        import re
        ids=[re.search(r'(?:gpu|/)(\d+)\s*$',line) for line in Path(gpu_file).read_text().splitlines()]
        ids=[m.group(1) for m in ids if m]
        if ids:return ids[0],None,'PBS_GPUFILE'
    job=os.environ.get('PBS_JOBID')
    if not job:raise RuntimeError('GPU work requires an active PBS allocation')
    claims=Path.home()/'.slamorphfl_gpu_claims';claims.mkdir(exist_ok=True)
    for _ in range(40):
        rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()))
        rows=sorted(rows,key=lambda row:(-int(row[2]),int(row[0])))
        for index,uuid,free in rows:
            index=index.strip();uuid=uuid.strip()
            if int(free)<max(16000,5000*int(os.environ.get('SLA_WORKERS','2'))):continue
            claim=claims/(platform.node()+'-'+index)
            try:claim.mkdir()
            except FileExistsError:continue
            (claim/'owner.json').write_text(json.dumps(dict(job=job,host=platform.node(),gpu=index)))
            return index,str(claim),'Most free memory within count-only PBS allocation; each worker uses a 4.5 percent memory cap'
        time.sleep(3)
    raise RuntimeError('No GPU with sufficient memory within this allocated host')

if __name__=='__main__':
    device,claim,source=select()
    (ROOT/('gpu_binding_'+os.environ['PBS_JOBID']+'.json')).write_text(json.dumps(dict(device=device,claim=claim,source=source)))
    print(device)
