"""Prepare the admission directory from already verified completion inputs."""
from pathlib import Path
import shutil,json
from check_design import ROOT,verify,sha
def main():
    verify()
    src=ROOT.parent/'completion/data/prepared'
    dest=ROOT/'data/prepared';dest.mkdir(exist_ok=True,parents=True)
    names=['data_audit.json','v9_data_audit.json']
    names+=list(json.loads((src/'data_audit.json').read_text())['prepared_sha256'])
    names+=[f"{d}_split_{s}.json" for s in range(60,70) for d in ('cifar','wisdm','ucihar')]
    for name in names:
        if (dest/name).exists():
            if sha(dest/name)!=sha(src/name):raise ValueError(name)
        else:shutil.copyfile(src/name,dest/name)
    from validate import validate
    validate()
if __name__=='__main__':main()
