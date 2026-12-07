from pathlib import Path
import argparse, base64, hashlib, io, subprocess, tarfile
parser=argparse.ArgumentParser(description='Package committed toolkit source for a bounded managed Studio smoke.')
parser.add_argument('--repo', type=Path, default=Path('.'))
parser.add_argument('--output', type=Path, default=Path('model-bundle.sbatch'))
args=parser.parse_args()
repo=args.repo
if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--untracked-files=no'],text=True).strip():
 raise SystemExit('Commit tracked changes before packaging a benchmark run.')
commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as archive:
 tracked=subprocess.check_output(['git','-C',str(repo),'ls-files','src','tests'],text=True).splitlines()
 for p in [repo/n for n in tracked if n.endswith('.py')]+[repo/'pyproject.toml',repo/'README.md']:
  archive.add(p,arcname=str(p.relative_to(repo)))
blob=buf.getvalue();digest=hashlib.sha256(blob).hexdigest()
script='''#!/usr/bin/env bash
#SBATCH --job-name=tfm-imputation-model
#SBATCH --gpus=1
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
mkdir -p "$TMPDIR/checkout"
cd "$TMPDIR/checkout"
python3 - <<'UNPACK'
import base64,hashlib,io,tarfile
blob=base64.b64decode('BUNDLE')
assert hashlib.sha256(blob).hexdigest()=='DIGEST'
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as f:
 f.extractall('.')
UNPACK
export TFM_TOOLKIT_COMMIT=COMMIT
export PYTHONPATH="$PWD/src"
if test -x /home/dooho/research/causilo/.venv/bin/python; then
 PY=/home/dooho/research/causilo/.venv/bin/python
else
 python3 -m venv --system-site-packages "$TMPDIR/imputation-venv"
 PY="$TMPDIR/imputation-venv/bin/python"
 "$PY" -m pip install 'causilo==1.5.1' 'pandas>=2.2' 'numpy>=1.26'
fi
"$PY" -c 'import importlib.metadata as m; print("\\n".join(sorted(f"{p.metadata[chr(78)+chr(97)+chr(109)+chr(101)]}=={p.version}" for p in m.distributions())))' > "$NUMS_RESULT_DIR/dependencies.txt"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
"$PY" -c 'import torch; print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0))'
"$PY" -m unittest discover -s tests
WEIGHTS=$(find /inputs/checkpoints/data -type f -path '*/regressor/model.safetensors' -print -quit)
test -n "$WEIGHTS"
CHECKPOINT_ROOT=$(dirname "$(dirname "$WEIGHTS")")
find "$CHECKPOINT_ROOT" -type f -name '*.safetensors' -exec sha256sum {} + > "$NUMS_RESULT_DIR/checkpoint-sha256.txt"
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.benchmark --backend causilo --device cuda --checkpoint-root "$CHECKPOINT_ROOT" --repeats 3 --output "$NUMS_RESULT_DIR/causilo-smoke.json"
'''.replace('BUNDLE',base64.b64encode(blob).decode()).replace('DIGEST',digest).replace('=COMMIT','="'+commit+'"')
assert len(script.encode())<32768
args.output.write_text(script)
print(dict(commit=commit,source_archive_sha256=digest,script_bytes=len(script.encode())))
