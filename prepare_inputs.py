"""Recreate both sets of inputs from the public benchmark archives."""
import argparse
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from verify_release import (CONFIG, EXT, ROOT, MANIFESTS, checksum, partitions,
                            read, require, split_name, verify)

EVIDENCE = "a747ec00522bd066adbe09e64a588597318024f8e6e6de5295d74a3a2d11eb4f"


def run(script):
    subprocess.run([sys.executable, str(script)], cwd=script.parent, check=True)


def prepared(folder):
    return folder / "data" / "prepared"


def copy_audits(folder):
    for src in CONFIG.glob("*audit.json"):
        if src.name == "v9_data_audit.json" and folder == ROOT:
            continue
        shutil.copyfile(src, prepared(folder) / src.name)


def use_evidence(path):
    import hashlib
    with zipfile.ZipFile(path) as outer:
        raw = outer.read("frozen_v9_evidence.zip") if "frozen_v9_evidence.zip" in outer.namelist() else path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == EVIDENCE, "frozen experiment archive")
    splits = partitions()
    with zipfile.ZipFile(io.BytesIO(raw)) as guarded:
        with zipfile.ZipFile(io.BytesIO(guarded.read("prefix_benchmark_evidence.zip"))) as prefix:
            for folder, name, _, _ in MANIFESTS:
                source = guarded if folder == EXT else prefix
                for filename in {split_name(c["config"]) for c in read(folder / name)["cases"]}:
                    require(Path(filename).name == filename, "partition name")
                    content = source.read("data/prepared/" + filename)
                    require(hashlib.sha256(content).hexdigest() == splits[filename], filename)
                    (prepared(folder) / filename).write_bytes(content)


def share_arrays():
    for name, expected in read(CONFIG / "data_audit.json")["prepared_sha256"].items():
        src = prepared(ROOT) / name
        require(checksum(src) == expected, name)
        target = prepared(EXT) / name
        try:
            os.link(src, target)
        except OSError:
            shutil.copyfile(src, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, help="Reuse only the archived partition JSON files")
    args = parser.parse_args()
    verify()
    for folder in (ROOT, EXT):
        work = prepared(folder)
        if work.exists() and any(work.iterdir()):
            raise FileExistsError(f"Refusing to overwrite inputs in {work}. Use a clean checkout.")
    for folder in (ROOT, EXT):
        prepared(folder).mkdir(parents=True, exist_ok=True)
        (folder / "analysis").mkdir(exist_ok=True)
    run(ROOT / "acquire.py")
    if args.evidence:
        use_evidence(args.evidence)
        copy_audits(ROOT)
        run(ROOT / "prepare_frozen_inputs.py")
        share_arrays()
    else:
        for name in ("prepare_data", "prepare_validation_splits", "prepare_extension_splits", "prepare_ucihar"):
            run(ROOT / (name + ".py"))
        share_arrays()
        run(EXT / "prepare_v9_data.py")
        # Preserve the LF serialisation used for the original file identities.
        for folder in (ROOT, EXT):
            for path in prepared(folder).glob("*_split_*.json"):
                data = path.read_bytes()
                if b"\r\n" in data:
                    path.write_bytes(data.replace(b"\r\n", b"\n"))
    require(checksum(ROOT / "data/uci_har_official.zip") == read(CONFIG / "ucihar_data_audit.json")["archive_sha256"], "UCI HAR")
    # Install the recorded audit metadata after reconstruction. All arrays and
    # all partitions required by the four manifests are checked independently.
    for folder in (ROOT, EXT):
        copy_audits(folder)
    verify(prepared=True)


if __name__ == "__main__":
    main()
