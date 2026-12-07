"""Emit a self-contained managed Studio smoke request (no node-local paths)."""
import argparse
import base64
from importlib.resources import files
from pathlib import Path
import re
import subprocess

PIP_URL = ('https://files.pythonhosted.org/packages/07/25/'
           'ee8c38ae72d66b844ce8eb9711ba905dba21ca1a8a0c960057c41cd23337/'
           'pip-26.3-py3-none-any.whl')
PIP_SHA256 = 'f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13'


def build_request(commit: str) -> str:
    if not re.fullmatch('[0-9a-f]{40}', commit):
        raise ValueError('Supply the full committed source SHA.')
    script = '''#!/usr/bin/env bash
#SBATCH --job-name=label-error-smoke
#SBATCH --gpus=1
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-10}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HOME="$TMPDIR/huggingface"
export TFM_BOOTSTRAP_ROOT="$TMPDIR/label-error-bootstrap"
python3 -m venv --without-pip --system-site-packages "$TFM_BOOTSTRAP_ROOT/venv"
TFM_PYTHON="$TFM_BOOTSTRAP_ROOT/venv/bin/python"
export TFM_PIP_WHEEL="$TFM_BOOTSTRAP_ROOT/pip.whl"
python3 - <<'PIPBOOT'
import hashlib, os, urllib.request
from pathlib import Path
'''
    script += f'body=urllib.request.urlopen({PIP_URL!r}, timeout=60).read()\n'
    script += f'if hashlib.sha256(body).hexdigest() != {PIP_SHA256!r}:\n'
    script += '    raise RuntimeError("pip wheel checksum mismatch")\n'
    script += '''Path(os.environ['TFM_PIP_WHEEL']).write_bytes(body)
PIPBOOT
export PYTHONPATH="$TFM_PIP_WHEEL"
"$TFM_PYTHON" -m pip install causilo==1.5.1
"$TFM_PYTHON" - <<'PYCODE'
import base64, os
from pathlib import Path
root=Path(os.environ['TFM_BOOTSTRAP_ROOT'])/'src'
'''
    for parent in ('tfm_toolkit', 'tfm_toolkit/tools', 'tfm_toolkit/tools/evaluation'):
        script += f"p=root/{parent!r}; p.mkdir(parents=True,exist_ok=True); (p/'__init__.py').touch()\n"
    package = files('tfm_toolkit.tools.evaluation.label_error_detection')
    for name in ('__init__.py', 'smoke.py'):
        encoded = base64.b64encode(package.joinpath(name).read_bytes()).decode('ascii')
        script += "p=root/'tfm_toolkit/tools/evaluation/label_error_detection'; p.mkdir(parents=True,exist_ok=True)\n"
        script += f'(p/{name!r}).write_bytes(base64.b64decode({encoded!r}))\n'
    script += f'PYCODE\nexport TFM_SOURCE_COMMIT={commit}\n'
    script += '''export PYTHONPATH="$TFM_BOOTSTRAP_ROOT/src"
"$TFM_PYTHON" -m tfm_toolkit.tools.evaluation.label_error_detection.smoke --output "$NUMS_RESULT_DIR/smoke-cache.json"
PYTHONPATH="$TFM_PIP_WHEEL" "$TFM_PYTHON" -m pip freeze > "$NUMS_RESULT_DIR/runtime-freeze.txt"
'''
    if len(script.encode()) > 32768:
        raise ValueError('Studio script exceeds the managed 32 KiB limit.')
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source-commit', help='Full SHA, required outside the source checkout.')
    args = parser.parse_args()
    commit = args.source_commit or subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], text=True).strip()
    args.output.write_text(build_request(commit))
    print(f'Wrote {args.output} for source {commit}')


if __name__ == '__main__':
    main()
