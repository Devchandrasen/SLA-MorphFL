"""Read retained event logs without changing the completed study."""
from pathlib import Path
import argparse,gzip,hashlib,json
import numpy as np
from secondary_analysis import ROOT,read,cohort,sha
p=argparse.ArgumentParser();p.add_argument('--event-root',required=True);a=p.parse_args()
source=Path(a.event_root).resolve();manifest=read('analysis/analysis_manifest.json');runs=[]
for r in sorted(cohort(read('analysis/records.json')),key=lambda v:v['run_id']):
    rel='results/'+r['run_id']+'/events.jsonl.gz';path=source/rel
    expected=manifest['per_run_sha256'][rel];assert sha(path)==expected,rel
    seen=np.zeros((600,120),dtype=bool)
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for line in f:
            event=json.loads(line);i=int(event['client']);t=int(event['round'])
            assert not seen[i,t];seen[i,t]=True
    counts=seen.sum(1);assert counts.tolist()==r['result']['selections'],r['run_id']
    gaps=[int(np.diff(np.r_[-1,np.flatnonzero(v),120]).max()-1) for v in seen]
    runs.append(dict(run_id=r['run_id'],dataset=r['config']['dataset'],method=r['config']['method'],seed=r['config']['seed'],
        event_relative_path=rel,event_sha256=expected,selection_counts=counts.tolist(),longest_gaps=gaps))
output=dict(status='passed',check='Every raw event archive matches its frozen audit hash and every reconstructed participation count matches its saved result',
    source_manifest_sha256=sha(ROOT/'analysis/analysis_manifest.json'),runs=runs)
(ROOT/'analysis/secondary_participation_history.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
print('PARTICIPATION_HISTORIES_VERIFIED',len(runs),flush=True)
