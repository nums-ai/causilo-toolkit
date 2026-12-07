"""Source identity for Git checkouts and committed NUMS source archives."""
import hashlib
import os
from pathlib import Path
import re
import subprocess


def source_commit(*, required=True):
    declared = os.environ.get('TFM_SOURCE_COMMIT')
    if declared is not None and not re.fullmatch('[0-9a-f]{40}', declared):
        raise ValueError('TFM_SOURCE_COMMIT must be the full execution-plan Git SHA.')
    root = Path(__file__).resolve().parents[5]
    try:
        actual = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                          stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        actual = None
    if actual and declared and actual != declared:
        raise ValueError('Declared execution-plan source commit differs from the Git checkout.')
    if actual or declared:
        return actual or declared
    if required:
        raise RuntimeError('Source archive lacks Git metadata; pass its exact execution-plan commit via TFM_SOURCE_COMMIT.')
    return None


def source_file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
