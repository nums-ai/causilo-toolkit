"""Prepare only pinned public Kumo bytes inside an allocated worker.

Model execution is a separate fresh process with HF_HUB_OFFLINE=1. This command
does not authenticate or accept terms, and never falls back to another revision.
"""
import argparse
import hashlib
import json
from pathlib import Path

from ._execution import worker_context
from ._provenance import source_commit
from tfm_toolkit.backends.probabilities import (
    KUMO_REVISION, KUMO_CONFIG_SHA256, KUMO_SHA256,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpus', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    context = worker_context(args.cpus)
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(repo_id='nvidia/Kumo-Tabular', revision=KUMO_REVISION,
                                 allow_patterns=['config.json', 'small/classifier.pt'],
                                 token=False, max_workers=1))
    hashes = {}
    for name, expected in [('config.json', KUMO_CONFIG_SHA256), ('small/classifier.pt', KUMO_SHA256)]:
        digest = hashlib.sha256()
        with (root / name).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        hashes[name] = digest.hexdigest()
        if hashes[name] != expected:
            raise RuntimeError('Kumo checkpoint/config bytes do not match the frozen identity.')
    # SDM requests this release tag. Bind it only after verifying immutable bytes.
    ref = root.parent.parent / 'refs' / 'v1.0.1'
    ref.parent.mkdir(parents=True, exist_ok=True)
    if ref.exists() and ref.read_text().strip() != KUMO_REVISION:
        raise RuntimeError('Refusing to replace a mismatched existing Kumo cache tag.')
    ref.write_text(KUMO_REVISION)
    receipt = dict(repository='nvidia/Kumo-Tabular', revision=KUMO_REVISION,
                   sha256=hashes, execution_context=context, git_commit=source_commit(),
                   purpose='noncommercial research benchmark; no weight redistribution')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
