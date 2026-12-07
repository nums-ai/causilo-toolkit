#!/usr/bin/env bash
# Whole-node Pool workload: eight independent device owners, four CPU threads each.
set -euo pipefail
: "${RESULT_DIR:?NUMS must provide a persistent result mount}"
: "${TFM_TOOLKIT_COMMIT:?Pass the submitted Git SHA through the explicit env command}"
trap 'status=$?; printf "{\"payload_exit_code\":%s}\n" "$status" > "$RESULT_DIR/payload-status.json"' EXIT
TFM_ROOT="$PWD"
TFM_SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/tfm-imputation.XXXXXXXX")
export UV_CACHE_DIR="$TFM_SCRATCH/uv-cache" UV_PYTHON_INSTALL_DIR="$TFM_SCRATCH/python"
export HF_HOME="$TFM_SCRATCH/hf" HF_HUB_CACHE="$TFM_SCRATCH/hf/hub"
export OPENML_CACHE_DIR="$TFM_SCRATCH/openml" XDG_CONFIG_HOME="$TFM_SCRATCH/config"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_DISABLE_TELEMETRY=1 TRITON_DEFAULT_FP_FUSION=1
export TRITON_CACHE_DIR="$TFM_SCRATCH/triton"
export PYTHONPATH="$TFM_ROOT/src"
export TFM_SCRATCH
/opt/tabular-eval/runtime/controller/bin/python - <<'BOOTSTRAP'
import hashlib,io,os,pathlib,tarfile,urllib.request
blob=urllib.request.urlopen('https://github.com/astral-sh/uv/releases/download/0.12.23/uv-x86_64-unknown-linux-gnu.tar.gz',timeout=60).read()
assert hashlib.sha256(blob).hexdigest()=='9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6'
with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as archive:
    binary=archive.extractfile('uv-x86_64-unknown-linux-gnu/uv').read()
path=pathlib.Path(os.environ['TFM_SCRATCH'])/'uv'
path.write_bytes(binary); path.chmod(0o755)
BOOTSTRAP
UV="$TFM_SCRATCH/uv"
"$UV" --version > "$RESULT_DIR/installer.txt"
"$UV" venv --python 3.12 "$TFM_SCRATCH/venv"
PY="$TFM_SCRATCH/venv/bin/python"
"$UV" pip install --python "$PY" --index-url https://pypi.org/simple \
  'torch==2.15.0' 'numpy==2.5.5' 'pandas==2.3.3' 'scipy==1.18.1' \
  'scikit-learn==1.7.2' 'openml==0.15.1' 'causilo==1.5.1' \
  'structured-data-models==0.3.0' 'tabpfn==6.0.0' 'einops==0.8.2' \
  'networkx==3.6.1' 'xgboost==3.2.0'
"$UV" pip freeze --python "$PY" > "$RESULT_DIR/dependencies.txt"
"$PY" -m unittest discover -s tests
for revision in original plus; do
 git clone --quiet --filter=blob:none --no-checkout https://github.com/jacobf18/tabular.git "$TFM_SCRATCH/tabular-$revision"
done
git -C "$TFM_SCRATCH/tabular-original" checkout --quiet d5039363df436b947ba8e4631bbd0488bb0d71d3
git -C "$TFM_SCRATCH/tabular-plus" checkout --quiet 2cf54ac47dbcc1154b35e875b527ed0c42a9f416
WEIGHTS=$(find /inputs/checkpoints/data -type f -path '*/regressor/model.safetensors' -print -quit)
test -n "$WEIGHTS"
CHECKPOINT_ROOT=$(dirname "$(dirname "$WEIGHTS")")
export CHECKPOINT_ROOT
"$PY" - <<'ASSETS'
import hashlib,json,os,pathlib,platform
from huggingface_hub import snapshot_download
from tfm_toolkit.tools.data.missing_value_imputation.numeric_comparators import digest,CHECKPOINTS,CONFIGS
root=pathlib.Path(os.environ['TFM_SCRATCH'])
weights=pathlib.Path(os.environ['CHECKPOINT_ROOT'])/'regressor/model.safetensors'
assert digest(weights)=='0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be'
bundle=root/'numeric-checkpoints'
snapshot_download('Tabimpute/TabImpute',revision='53c062ee6f9376bf8f346fb3cf0d2231392f8872',local_dir=str(bundle),allow_patterns=['tabimpute_001.ckpt','matrixformer/impute/config.json','matrixformer/recsys/config.json','matrixformer/impute/best_validation_checkpoint.pth','matrixformer/recsys/best_validation_checkpoint.pth'])
assert digest(bundle/'tabimpute_001.ckpt')==CHECKPOINTS['tabimpute']
for name in ('impute','recsys'):
    assert digest(bundle/'matrixformer'/name/'best_validation_checkpoint.pth')==CHECKPOINTS[name]
    assert digest(bundle/'matrixformer'/name/'config.json')==CONFIGS[name]
kumo=snapshot_download('nvidia/Kumo-Tabular',revision='v1.0.1',allow_patterns=['large/regressor.pt','config.json'])
assert digest(pathlib.Path(kumo)/'large/regressor.pt')=='745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421'
result=dict(git_commit=os.environ['TFM_TOOLKIT_COMMIT'],python=platform.python_version(),
            allocated_gpus=8,device_workers=8,threads_per_worker=4,wall_limit_seconds=10800,
            pool_profile='One whole 8-GPU node; NUMS assigns 108 CPU/1738.3 GiB VESSL or 124 CPU/1536 GiB Nebius',
            checkpoint_revisions=dict(causilo='4ca2275bae85014a19422e8c18fcf8f24c5c14e1',kumo='v1.0.1',numeric='53c062ee6f9376bf8f346fb3cf0d2231392f8872'))
(pathlib.Path(os.environ['RESULT_DIR'])/'workload.json').write_text(json.dumps(result,indent=2)+'\n')
ASSETS
export PYTHONPATH="$TFM_SCRATCH/tabular-original/mcpfn/src:$TFM_ROOT/src"
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.prepare_numeric \
  --source "$TFM_SCRATCH/tabular-original" --output "$RESULT_DIR/missbench-inputs" --workers 8
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.numeric_pool \
  --data-root "$RESULT_DIR/missbench-inputs" --original-source "$TFM_SCRATCH/tabular-original" \
  --plus-source "$TFM_SCRATCH/tabular-plus" --bundle "$TFM_SCRATCH/numeric-checkpoints" \
  --checkpoint-root "$CHECKPOINT_ROOT" --output "$RESULT_DIR/numeric" --shards 8 --repeats 20
exit 0
