"""Verify all run identities against the recorded experiment inputs, without a GPU."""
from pathlib import Path
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent
EXT = ROOT / "completion"
CONFIG = ROOT / "config"
PREFIX_CODE = "3b95d98e872c58d06a2f31c66c24494f228ba15b06f8cc5bd705e37f91ab69b8"
GUARDED_CODE = "c8759c9629d7884ae2a82d9a3a0df0f258bd9575bc64582bddb678a0d6676aaa"
MANIFESTS = (
    (ROOT, "tuning_manifest.json", 168, True),
    (ROOT, "study_manifest.json", 2100, False),
    (EXT, "v9_validation_manifest.json", 336, True),
    (EXT, "v9_final_manifest.json", 640, False),
)


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, label):
    if not condition:
        raise ValueError(f"Mismatch or missing input: {label}")


def split_name(cfg):
    suffix = "" if cfg["alpha"] == 0.3 else "_alpha" + str(cfg["alpha"]).replace(".", "p")
    if cfg["split_id"]:
        suffix += "_subject" + str(cfg["split_id"])
    return f"{cfg['dataset']}_split_{cfg['seed']}{suffix}.json"


def partitions():
    hashes = {}
    for name in ("extension", "validation", "ucihar", "v9"):
        hashes.update(read(CONFIG / f"{name}_data_audit.json")["split_sha256"])
    return hashes


def verify(prepared=False):
    baseline = read(EXT / "V8_SOURCE_BASELINE.json")["files"]
    require(len(baseline) == 13, "scientific file count")
    for name, expected in baseline.items():
        require(checksum(ROOT / name) == expected, name)
    code = {}
    for folder, expected in ((ROOT, PREFIX_CODE), (EXT, GUARDED_CODE)):
        h = hashlib.sha256()
        for name in baseline:
            h.update(name.encode() + b"\0" + (folder / name).read_bytes())
        code[folder] = h.hexdigest()
        require(code[folder] == expected, folder.name)
    require((EXT / "V9_SOURCE_LOCK.sha256").read_text().strip() == GUARDED_CODE, "source lock")
    require(checksum(ROOT / "study_manifest.json") == (ROOT / "STUDY_LOCK.sha256").read_text().strip(), "prefix manifest")
    prefix = read(ROOT / "study_manifest.json")
    for key, path in (("revision_protocol", ROOT / "revision_protocol.json"),
                      ("extension_data", CONFIG / "extension_data_audit.json"),
                      ("ucihar_data", CONFIG / "ucihar_data_audit.json")):
        require(checksum(path) == prefix[key + "_sha256"], path.name)
    require(checksum(EXT / "V9_PROTOCOL.json") == read(EXT / "v9_validation_manifest.json")["protocol_sha256"], "completion protocol")
    for manifest_path, expected in (
        (ROOT / "tuning_manifest.json", "0d1e760c7e6eddc6464d758d375ef9e64925e19eb13bab5b651e3bbd4c42bfba"),
        (EXT / "v9_validation_manifest.json", "bc77bc4689cdebf5020bdd07a60c9e5567fd825b0add51da7d8115027d9d114e"),
        (EXT / "v9_final_manifest.json", "109dd9141c074025d943e14d76e8878a8435a153bbde979dba82cd9b1d216c8f"),
    ):
        require(checksum(manifest_path) == expected, manifest_path.name)
    data = checksum(CONFIG / "data_audit.json")
    validation = checksum(CONFIG / "validation_data_audit.json")
    splits = partitions()
    total = 0
    for folder, name, n, tuning in MANIFESTS:
        manifest = read(folder / name)
        require(manifest["code_sha256"] == code[folder], name)
        require(len(manifest["cases"]) == n, name)
        profile = checksum(folder / "security_profile.json")
        ids = set()
        for case in manifest["cases"]:
            cfg = case["config"]
            require(cfg["validation_only"] == tuning, case["run_id"])
            record = dict(config=cfg, split=splits[split_name(cfg)], code=code[folder],
                          data=data, security=profile, validation=validation if tuning else None)
            rid = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:20]
            require(rid == case["run_id"] and rid not in ids, case["run_id"])
            ids.add(rid)
        total += n
        print(f"{name}: {n} run identities verified")
    if prepared:
        arrays = read(CONFIG / "data_audit.json")["prepared_sha256"]
        for folder in (ROOT, EXT):
            dest = folder / "data" / "prepared"
            for filename, expected in arrays.items():
                require(checksum(dest / filename) == expected, filename)
            for audit in CONFIG.glob("*audit.json"):
                if folder == ROOT and audit.name == "v9_data_audit.json":
                    continue
                require(checksum(dest / audit.name) == checksum(audit), audit.name)
        seen = set()
        for folder, name, _, _ in MANIFESTS:
            for case in read(folder / name)["cases"]:
                filename = split_name(case["config"])
                path = folder / "data" / "prepared" / filename
                if path not in seen:
                    require(checksum(path) == splits[filename], filename)
                    seen.add(path)
        print(f"Verified {len(seen)} partitions in total and {len(arrays)} arrays in each experiment directory")
    print(f"Verified {total} case identities. No model training or result evaluation was performed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", action="store_true", help="Also hash local arrays and partition files")
    verify(parser.parse_args().prepared)
