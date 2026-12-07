"""Generate a time-limited Studio batch for a pushed, committed toolkit source."""
import argparse
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=Path('imputation.sbatch'))
    parser.add_argument('--track', choices=['smoke', 'mixed-pilot'], default='smoke')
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
export TRITON_CACHE_DIR="$TMPDIR/triton-cache"
git clone --quiet --no-checkout SOURCE_URL "$TMPDIR/checkout"
cd "$TMPDIR/checkout"
git checkout --quiet COMMIT
export TFM_TOOLKIT_COMMIT=COMMIT
export PYTHONPATH="$PWD/src"
python3 -m venv "$TMPDIR/audit-venv"
PY="$TMPDIR/audit-venv/bin/python"
"$PY" -m pip install --disable-pip-version-check \\
  'torch==2.15.0' 'causilo==1.5.1' 'numpy==2.5.5' 'pandas==2.3.3' \\
  'scipy==1.18.1' 'scikit-learn==1.9.1' 'pyarrow==24.0.0' 'openml==0.15.1' \\
  'autogluon.core==1.6.4b20261109' 'autogluon.common==1.6.4b20261109' \\
  'autogluon.features==1.6.4b20261109'
"$PY" -m pip freeze > "$NUMS_RESULT_DIR/dependencies.txt"
export HF_HOME="$TMPDIR/hf-home"
export HF_HUB_CACHE=/inputs/checkpoints/data/hub
export HF_HUB_OFFLINE=1
"$PY" -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0))'
"$PY" -m unittest discover -s tests
WEIGHTS=$(find /inputs/checkpoints/data -type f -path '*/regressor/model.safetensors' -print -quit)
test -n "$WEIGHTS"
CHECKPOINT_ROOT=$(dirname "$(dirname "$WEIGHTS")")
find "$CHECKPOINT_ROOT" -type f -name '*.safetensors' -exec sha256sum {} + > "$NUMS_RESULT_DIR/checkpoint-sha256.txt"
WORKLOAD
'''
    if args.track == 'smoke':
        workload = '''"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.benchmark --backend causilo --device cuda --checkpoint-root "$CHECKPOINT_ROOT" --repeats 3 --output "$NUMS_RESULT_DIR/causilo-smoke.json"'''
    else:
        workload = f'''"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_data --task-id {args.task_id} --cache "$TMPDIR/openml" --output "$NUMS_RESULT_DIR/tabarena-inputs"
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_benchmark --data-root "$NUMS_RESULT_DIR/tabarena-inputs" --output "$NUMS_RESULT_DIR/mixed-pilot" --backend causilo --device cuda --task-id {args.task_id} --pattern {args.pattern} --methods toolkit median_mode native --repeats 1'''
    script = script.replace('TRACK', args.track).replace('SOURCE_URL', shlex.quote(args.source_url))
    script = script.replace('=COMMIT', '=' + commit).replace('checkout --quiet COMMIT', 'checkout --quiet ' + commit)
    script = script.replace('WORKLOAD', workload)
    args.output.write_text(script)
    print(dict(commit=commit, source_url=args.source_url, track=args.track, script_bytes=len(script.encode())))


if __name__ == '__main__':
    main()
