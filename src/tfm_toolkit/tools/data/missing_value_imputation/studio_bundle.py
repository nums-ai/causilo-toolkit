"""Generate a time-limited Studio batch for a pushed, committed toolkit source."""
import argparse
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('imputation.sbatch'))
    parser.add_argument('--track', choices=['smoke', 'mixed-pilot', 'mixed-data'], default='smoke')
    parser.add_argument('--backend', choices=['causilo', 'kumo'], default='causilo')
    parser.add_argument('--source-url', default='https://github.com/nums-ai/tfm-toolkit.git')
    parser.add_argument('--task-id', type=int, default=363612)
    parser.add_argument('--pattern', choices=['mcar10', 'mcar30', 'mar30'], default='mcar10')
    args = parser.parse_args()
    def git(*command):
        return subprocess.check_output(['git', '-C', str(args.repo), *command], text=True).strip()
    if git('status', '--porcelain', '--untracked-files=no'):
        raise SystemExit('Commit tracked changes before generating a benchmark batch.')
    commit = git('rev-parse', 'HEAD')
    # Source is fetched inside the allocation, avoiding both node-local paths and
    # Studio's 32-KiB script limit. Push the commit before submitting this batch.
    script = '''#!/usr/bin/env bash
#SBATCH --job-name=tfm-imputation-TRACK
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=00:15:00
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_DISABLE_TELEMETRY=1 TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR="$TMPDIR/triton-cache" UV_CACHE_DIR="$TMPDIR/uv-cache"
git clone --quiet --no-checkout SOURCE_URL "$TMPDIR/checkout"
cd "$TMPDIR/checkout"
git checkout --quiet COMMIT
export TFM_TOOLKIT_COMMIT=COMMIT
export PYTHONPATH="$PWD/src"
if command -v uv >/dev/null 2>&1; then
 UV=$(command -v uv)
else
 python3 - <<'BOOTSTRAP'
import hashlib,io,os,pathlib,tarfile,urllib.request
blob=urllib.request.urlopen('https://github.com/astral-sh/uv/releases/download/0.12.23/uv-x86_64-unknown-linux-gnu.tar.gz', timeout=60).read()
assert hashlib.sha256(blob).hexdigest()=='9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6'
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as archive:
 binary=archive.extractfile('uv-x86_64-unknown-linux-gnu/uv').read()
path=pathlib.Path(os.environ['TMPDIR'])/'uv'
path.write_bytes(binary)
path.chmod(0o755)
BOOTSTRAP
 UV="$TMPDIR/uv"
fi
"$UV" --version > "$NUMS_RESULT_DIR/installer.txt"
"$UV" venv --python python3 "$TMPDIR/audit-venv"
PY="$TMPDIR/audit-venv/bin/python"
"$UV" pip install --python "$PY" --index-url https://pypi.org/simple \\
  'torch==2.15.0' BACKEND_PACKAGE 'numpy==2.5.5' 'pandas==2.3.3' \\
  'scipy==1.18.1' 'scikit-learn==1.9.1' 'pyarrow==24.0.0' 'openml==0.15.1' \\
  'autogluon.core==1.6.4b20261109' 'autogluon.common==1.6.4b20261109' \\
  'autogluon.features==1.6.4b20261109'
"$UV" pip freeze --python "$PY" > "$NUMS_RESULT_DIR/dependencies.txt"
export HF_HOME="$TMPDIR/hf-home"
BACKEND_CACHE
"$PY" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'
"$PY" -m unittest discover -s tests
BACKEND_CHECKPOINT
WORKLOAD
'''
    if args.track == 'smoke':
        workload = '''"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.benchmark --backend BACKEND --device cuda CHECKPOINT_ARG --repeats 3 --output "$NUMS_RESULT_DIR/BACKEND-smoke.json"'''
    elif args.track == 'mixed-pilot':
        workload = f'''"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_data --task-id {args.task_id} --cache "$TMPDIR/openml" --output "$NUMS_RESULT_DIR/tabarena-inputs"
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_benchmark --data-root "$NUMS_RESULT_DIR/tabarena-inputs" --output "$NUMS_RESULT_DIR/mixed-pilot" --backend BACKEND --device cuda --task-id {args.task_id} --pattern {args.pattern} --methods toolkit median_mode native --repeats 1'''
    else:
        workload = '''"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_data --cache "$TMPDIR/openml" --output "$NUMS_RESULT_DIR/tabarena-inputs"
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.verify_mixed_inputs --data-root "$NUMS_RESULT_DIR/tabarena-inputs" --output "$NUMS_RESULT_DIR/verified-inputs.json"'''
    if args.backend == 'causilo':
        cache = 'export HF_HUB_CACHE=/inputs/checkpoints/data/hub\nexport HF_HUB_OFFLINE=1'
        checkpoint = """WEIGHTS=$(find /inputs/checkpoints/data -type f -path '*/regressor/model.safetensors' -print -quit)
test -n "$WEIGHTS"
CHECKPOINT_ROOT=$(dirname "$(dirname "$WEIGHTS")")
find "$CHECKPOINT_ROOT" -type f -name '*.safetensors' -exec sha256sum {} + > "$NUMS_RESULT_DIR/checkpoint-sha256.txt"
"""
    else:
        cache = 'export HF_HUB_CACHE="$HF_HOME/hub"'
        checkpoint = ''
    script = script.replace('BACKEND_PACKAGE', shlex.quote(
        'causilo==1.5.1' if args.backend == 'causilo' else 'structured-data-models==0.3.0'))
    if args.track == 'mixed-data':
        script = script.replace('#SBATCH --gpus=1', '#SBATCH --cpus-per-task=4')
        script = script.replace('00:15:00','00:45:00')
        script = script.replace("'torch==2.15.0'",'')
        script = script.replace(shlex.quote('causilo==1.5.1' if args.backend == 'causilo' else 'structured-data-models==0.3.0'),'')
        for package in ('autogluon.core','autogluon.common','autogluon.features'):
            script = script.replace("'"+package+"==1.6.4b20261109'",'')
        script = script.replace("\"$PY\" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'",'')
        cache, checkpoint = '', ''
    script = script.replace('BACKEND_CACHE', cache).replace('BACKEND_CHECKPOINT', checkpoint)
    workload = workload.replace('BACKEND', args.backend).replace('CHECKPOINT_ARG',
        '--checkpoint-root "$CHECKPOINT_ROOT"' if args.backend == 'causilo' else '')
    script = script.replace('WORKLOAD', workload)
    script = script.replace('TRACK', args.track).replace('SOURCE_URL', shlex.quote(args.source_url))
    script = script.replace('=COMMIT', '=' + commit).replace('checkout --quiet COMMIT', 'checkout --quiet ' + commit)
    args.output.write_text(script)
    print(dict(commit=commit, source_url=args.source_url, track=args.track, backend=args.backend, script_bytes=len(script.encode())))


if __name__ == '__main__':
    main()
