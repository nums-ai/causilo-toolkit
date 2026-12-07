"""Stage and verify the pinned public original GIFT Arrow snapshot on a worker.

Run through cpu_audit in a bounded remote CPU service. No model or hosted
inference is involved; downloads are anonymous and limited to manifest sources.
"""

import argparse
from hashlib import sha1, sha256
import json
from pathlib import Path, PurePosixPath
from time import perf_counter

from .gift_replay import manifest, source_name
from .cpu_audit import write


DATASET = "Salesforce/GiftEval"
DATA_REVISION = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"


def plan(configurations, siblings):
    names = {}
    for file in siblings:
        path = PurePosixPath(file.rfilename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unsafe dataset repository path.")
        if path.name == "dataset_info.json":
            names[str(path.parent).lower()] = str(path.parent)
    sources = sorted({source_name(configuration, names) for configuration in configurations})
    files = [file for file in siblings if file.rfilename == "README.md" or any(
        file.rfilename.startswith(source + "/") for source in sources)]
    if not files:
        raise ValueError("The pinned dataset contains no selected input files.")
    return sources, files


def verify_file(root, file):
    path = root / file.rfilename
    if not path.is_file() or path.stat().st_size != file.size:
        raise ValueError(f"Missing or wrong-size dataset file: {file.rfilename}")
    content = sha256()
    git_blob = sha1(f"blob {file.size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            content.update(chunk)
            if file.lfs is None:
                git_blob.update(chunk)
    if file.lfs is not None:
        if content.hexdigest() != file.lfs.sha256:
            raise ValueError(f"GIFT LFS checksum differs: {file.rfilename}")
        kind, expected = "sha256", file.lfs.sha256
    else:
        if len(file.blob_id or "") != 40 or git_blob.hexdigest() != file.blob_id:
            raise ValueError(f"GIFT Git blob checksum differs: {file.rfilename}")
        kind, expected = "git_blob_sha1", file.blob_id
    return dict(path=file.rfilename, bytes=file.size, sha256=content.hexdigest(),
                upstream_digest_kind=kind, upstream_digest=expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gift-checkout", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configuration", action="append")
    parser.add_argument("--list", action="store_true", help="Resolve and verify plan metadata without downloading")
    args = parser.parse_args()
    configurations, manifest_digest = manifest(args.gift_checkout)
    if args.configuration:
        if not set(args.configuration) <= set(configurations):
            raise ValueError("Unknown official configuration requested.")
        configurations = [c for c in configurations if c in args.configuration]
    from huggingface_hub import HfApi, snapshot_download
    started = perf_counter()
    info = HfApi(token=False).dataset_info(DATASET, revision=DATA_REVISION, files_metadata=True)
    if info.sha != DATA_REVISION:
        raise ValueError("Resolved GIFT data revision differs from the immutable pin.")
    sources, files = plan(configurations, info.siblings)
    report = dict(dataset=DATASET, data_revision=info.sha, configurations=configurations,
        manifest_sha256=manifest_digest, source_directories=sources,
        expected_bytes=sum(file.size for file in files), expected_files=len(files), state="planned")
    if args.list:
        write(args.output, report)
        return
    snapshot_download(repo_id=DATASET, repo_type="dataset", revision=DATA_REVISION,
        local_dir=args.data_root, allow_patterns=[file.rfilename for file in files],
        max_workers=2, token=False)
    records = [verify_file(args.data_root, file) for file in sorted(files, key=lambda f: f.rfilename)]
    report.update(state="verified", files=records,
        verified_manifest_sha256=sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
        elapsed_seconds=perf_counter() - started)
    write(args.output, report)
    print(f"Verified {len(sources)} original source directories for {len(configurations)} configurations.")


if __name__ == "__main__":
    main()
