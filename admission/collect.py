"""Pack audited outcome records only. No datasets or private connection data."""
from pathlib import Path
import zipfile,hashlib,json
root=Path(__file__).resolve().parent
def read(name):return json.loads((root/name).read_bytes())
res=read('analysis/LEDGER_CHECK.json');fresh=read('analysis/FRESH_CHECKPOINT_CHECK.json')
assert fresh['status']==res['status']=='passed' and res['final_runs']==100 and fresh['n']==20
paths=[root/'analysis'/f for f in ['LEDGER_CHECK.json','FRESH_CHECKPOINT_CHECK.json','participation_histories.json','partition_histograms.json','replay.csv']]
for c in read('manifest.json')['cases']:
    p=root/'results'/c['run_id']
    paths.extend(p/f for f in ('result.json','rounds.jsonl','provenance.json','DONE'))
with zipfile.ZipFile(root/'outcomes.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in paths:z.write(p,p.relative_to(root).as_posix())
print('TRANSFER_READY',hashlib.sha256((root/'outcomes.zip').read_bytes()).hexdigest())
