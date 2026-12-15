from pathlib import Path
import os,json
job=os.environ['PBS_JOBID']
for name in json.loads(Path('gpu_binding_'+job+'.json').read_text())['claims']:
    q=Path(name); assert q.parent==Path.home()/'.slamorphfl_gpu_claims'
    assert json.loads((q/'owner.json').read_text())['job']==job
    (q/'owner.json').unlink()
    q.rmdir()
