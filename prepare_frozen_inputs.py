"""Reconstruct public arrays while preserving every archived split and audit.

Running the original preparation scripts in an extracted evidence folder
can change audit JSON because that folder already contains later splits.
This wrapper rebuilds only arrays in a separate directory, verifies all
frozen array hashes and leaves the supplied JSON identities unchanged.
"""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,tempfile

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/prepared'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def prepare(download=False):
    if download:subprocess.run([sys.executable,'acquire.py'],cwd=ROOT,check=True)
    frozen=(DATA/'data_audit.json').read_bytes();audit=json.loads(frozen)
    json_hashes={p:sha(p) for p in DATA.glob('*.json')}
    with tempfile.TemporaryDirectory(prefix='_array_reconstruction_',dir=ROOT) as name:
        stage=Path(name).resolve()
        if not stage.is_relative_to(ROOT.resolve()):raise RuntimeError('Reconstruction escaped workspace')
        import prepare_data as base
        base.OUT=stage;base.cifar();base.wisdm()
        (stage/'data_audit.json').write_bytes(frozen)
        import prepare_ucihar as uci
        uci.OUT=stage;uci.prepare()
        actual_uci=json.loads((stage/'ucihar_data_audit.json').read_text())
        expected_uci=json.loads((DATA/'ucihar_data_audit.json').read_text())
        if actual_uci['archive_sha256']!=expected_uci['archive_sha256']:raise RuntimeError('Official UCI archive differs from frozen input')
        for filename,expected in audit['prepared_sha256'].items():
            p=stage/filename
            if sha(p)!=expected:raise RuntimeError('Reconstructed array hash differs '+filename)
        for filename,expected in audit['prepared_sha256'].items():
            target=DATA/filename
            if target.exists():
                if sha(target)!=expected:raise RuntimeError('Existing array differs '+filename)
            else:(stage/filename).replace(target)
    if any(sha(p)!=expected for p,expected in json_hashes.items()):raise RuntimeError('Frozen JSON identity changed')
    from study import run_id
    from control import Config
    count=0
    for manifest_name in ['tuning_manifest.json','study_manifest.json']:
        for case in json.loads((ROOT/manifest_name).read_text())['cases']:
            if run_id(Config(**case['config']))!=case['run_id']:raise RuntimeError('Reconstructed case identity differs')
            count+=1
    (ROOT/'FROZEN_INPUT_RECONSTRUCTION.json').write_text(json.dumps(dict(status='passed',array_count=len(audit['prepared_sha256']),
        array_sha256=audit['prepared_sha256'],case_identities_checked=count,frozen_json_unchanged=True),indent=2))
    print('ALL_ARRAY_HASHES_AND_FROZEN_CASE_IDENTITIES_MATCH',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--download',action='store_true')
    prepare(parser.parse_args().download)
