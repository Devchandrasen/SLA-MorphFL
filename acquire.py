"""Download original benchmark archives with hashes and safe extraction."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import tarfile
import time
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EXPECTED_SHA256={
    "cifar-10-python.tar.gz":"6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce",
    "WISDM_ar_v1.1.tar.gz":"e573791269aab4a629721cf04b6031b7cbf8e14261cd2bc86e65887a2bc592d7"}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()

def fetch(item):
    name, urls, expected_md5 = item
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / name
    if not target.exists():
        errors = []
        for url in urls:
            try:
                with requests.get(url, stream=True, timeout=(20, 90)) as r:
                    r.raise_for_status()
                    with open(target.with_suffix(target.suffix + ".part"), "wb") as f:
                        for block in r.iter_content(1024 * 1024):
                            if block:
                                f.write(block)
                target.with_suffix(target.suffix + ".part").replace(target)
                break
            except Exception as e:
                errors.append(str(e))
        else:
            raise RuntimeError(f"Download failed for {name}: {errors}")
    if expected_md5:
        h=hashlib.md5()
        with open(target, "rb") as f:
            for block in iter(lambda: f.read(1048576), b""):h.update(block)
        actual=h.hexdigest()
        if actual != expected_md5:
            raise RuntimeError(f"Archive checksum mismatch: {name}")
    checksum=sha256(target)
    if checksum!=EXPECTED_SHA256[name]:raise RuntimeError("Frozen archive SHA-256 mismatch: "+name)
    extracted = DATA / name.split(".tar")[0]
    extracted.mkdir(exist_ok=True)
    with tarfile.open(target, "r:gz") as t:
        t.extractall(extracted, filter="data")
    record = {"archive": name, "sources": urls, "bytes": target.stat().st_size,
              "sha256": checksum, "md5_verified": bool(expected_md5)}
    print(json.dumps(record), flush=True)
    return record

if __name__ == "__main__":
    items = [
        ("cifar-10-python.tar.gz", ["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"],
         "c58f30108f718f92721af3b95e74349a"),
        ("WISDM_ar_v1.1.tar.gz", [
            "https://www.cis.fordham.edu/wisdm/includes/datasets/latest/WISDM_ar_latest.tar.gz",
            "https://www.cis.fordham.edu/wisdm/includes/dataset/latest/WISDM_ar_v1.1.tar.gz"], None),
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(fetch, items))
    (DATA / "archive_manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
