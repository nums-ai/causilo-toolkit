#!/usr/bin/env bash
# Full mixed audit: eight device owners, four CPU threads each, 68 bounded task units.
set -euo pipefail
: "${RESULT_DIR:?NUMS must provide a persistent result mount}"
: "${TFM_TOOLKIT_COMMIT:?Pass the submitted Git SHA through the explicit env command}"
TFM_APPLICATION_DEADLINE=$(($(date +%s)+21600))
export TFM_APPLICATION_DEADLINE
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
  'structured-data-models==0.3.0' 'pyarrow==24.0.0' \
  'autogluon.core==1.6.4b20261109' 'autogluon.common==1.6.4b20261109' \
  'autogluon.features==1.6.4b20261109'
"$UV" pip freeze --python "$PY" > "$RESULT_DIR/dependencies.txt"
"$PY" -m unittest discover -s tests
WEIGHTS=$(find /inputs/checkpoints/data -type f -path '*/regressor/model.safetensors' -print -quit)
test -n "$WEIGHTS"
CHECKPOINT_ROOT=$(dirname "$(dirname "$WEIGHTS")")
export CHECKPOINT_ROOT
"$PY" - <<'ASSETS'
import json,os,pathlib
from huggingface_hub import snapshot_download
from tfm_toolkit.tools.data.missing_value_imputation.numeric_comparators import digest
root=pathlib.Path(os.environ['CHECKPOINT_ROOT'])
assert digest(root/'regressor/model.safetensors')=='0f4e40f1ca671dd5d85cbb159e7e638606274f02bc73cdf861265a10fedbf3be'
assert digest(root/'classifier/model.safetensors')=='b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2'
kumo=pathlib.Path(snapshot_download('nvidia/Kumo-Tabular',revision='v1.0.1',allow_patterns=['large/regressor.pt','large/classifier.pt','config.json']))
assert digest(kumo/'large/regressor.pt')=='745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421'
assert digest(kumo/'large/classifier.pt')=='cc21484316949641cc3d65a7bb6c36cdea854cc569435755ff23b850018ec613'
assert digest(kumo/'config.json')=='de7d618ec4019293e976e37371612ff9b8e71c22336c463a7225b0f130e78318'
(pathlib.Path(os.environ['RESULT_DIR'])/'workload.json').write_text(json.dumps(dict(
 git_commit=os.environ['TFM_TOOLKIT_COMMIT'],allocated_gpus=8,device_workers=8,
 threads_per_worker=4,application_wall_limit_seconds=21600,per_backend_task_limit_seconds=7200,
 expected_tasks_per_backend=34,expected_masks_per_backend=102,warm_repeats=20,
 causilo_version='1.5.1',kumo_version='0.3.0',kumo_precision='fp32',
 extensions_status='blocked_pending_accepted_provider_access',tabpfn_runtime_executed=False,
 checkpoint_policy='approved_private_cache_and_worker_scratch; no_weights_in_results'),indent=2)+'\n')
ASSETS
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_data \
 --output "$RESULT_DIR/tabarena-inputs" --cache "$TFM_SCRATCH/openml"
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.verify_mixed_inputs \
 --data-root "$RESULT_DIR/tabarena-inputs" --output "$RESULT_DIR/verified-inputs.json"
"$PY" - <<'VERIFY'
import json,os,pathlib
r=json.loads((pathlib.Path(os.environ['RESULT_DIR'])/'verified-inputs.json').read_text())
assert r['verified_tasks']==r['eligible_tasks']==34
VERIFY
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.mixed_pool \
 --data-root "$RESULT_DIR/tabarena-inputs" --checkpoint-root "$CHECKPOINT_ROOT" \
 --output "$RESULT_DIR/mixed" --shards 8 --repeats 20 --task-timeout 7200 \
 --deadline-unix "$TFM_APPLICATION_DEADLINE"
