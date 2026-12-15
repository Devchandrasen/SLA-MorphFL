"""Select exactly two devices charged to a two-GPU PBS allocation."""
from pathlib import Path
import csv,json,os,platform,re,subprocess,time
ROOT=Path(__file__).resolve().parent
job=os.environ.get('PBS_JOBID');assert job,'An active PBS allocation is required'
visible=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
claims=[];source='PBS CUDA_VISIBLE_DEVICES'
if visible and visible not in ['-1','NoDevFiles']:
    devices=visible.split(',')[:2];assert len(devices)==2,'Two assigned devices are required'
elif os.environ.get('PBS_GPUFILE') and Path(os.environ['PBS_GPUFILE']).is_file():
    found=[re.search(r'(?:gpu|/)(\d+)\s*$',line) for line in Path(os.environ['PBS_GPUFILE']).read_text().splitlines()]
    devices=list(dict.fromkeys(m.group(1) for m in found if m))[:2]
    assert len(devices)==2;source='PBS_GPUFILE'
else:
    # The site uses count-only allocations. Account-wide atomic claims prevent
    # this account's allocated jobs from selecting the same physical device.
    base=Path.home()/'.slamorphfl_gpu_claims';base.mkdir(exist_ok=True)
    devices=[];source='Two devices within count-only PBS allocation, with account-wide atomic claims'
    for attempt in range(40):
        rows=list(csv.reader(subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()))
        for index,free in sorted(rows,key=lambda r:(-int(r[1]),int(r[0]))):
            index=index.strip()
            if int(free)<16000:continue
            claim=base/(platform.node()+'-'+index)
            try:claim.mkdir()
            except FileExistsError:continue
            (claim/'owner.json').write_text(json.dumps(dict(job=job,host=platform.node(),gpu=index)))
            devices.append(index);claims.append(str(claim))
            if len(devices)==2:break
        if len(devices)==2:break
        for name in claims:
            claim=Path(name);(claim/'owner.json').unlink();claim.rmdir()
        devices=[];claims=[];time.sleep(3)
    assert len(devices)==2,'No two sufficiently free devices in the allocated host'
(ROOT/('gpu_binding_'+job+'.json')).write_text(json.dumps(dict(devices=devices,claims=claims,source=source)))
print(','.join(devices))
