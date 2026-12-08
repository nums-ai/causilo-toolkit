#!/bin/bash
set -euo pipefail
tool=src/tfm_toolkit/tools/decision/regression_prediction_intervals
output=${TFM_CAPTURE_OUTPUT:?}
python=${TFM_RUNTIME_PYTHON:?}
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tfm-interval.${TFM_REQUEST_ID}.XXXXXX")
"$python" "$tool/benchmarks/inspect_runtime.py" "$output/base-runtime.json"
# Bootstrap pip in our own directory, leaving the prepared runtime read-only.
"$python" -m venv "$scratch/bootstrap"
"$scratch/bootstrap/bin/python" -m pip install --disable-pip-version-check \
  --no-deps --target "$scratch/deps" MAPIE==1.6.0 numpy==2.5.5 pandas==2.3.3 \
  scikit-learn==1.9.1 scipy==1.18.1 joblib==1.6.0 narwhals==2.30.0 \
  python-dateutil==4.0.0 pytz==2026.6 threadpoolctl==3.8.0 tzdata==2026.6 cloudpickle==3.1.3
"$scratch/bootstrap/bin/python" -m pip install --disable-pip-version-check \
  --no-deps --target "$scratch/deps" causilo==1.5.1
export PYTHONPATH="$scratch/deps:$PWD/src"
backend=${TFM_BACKEND:-causilo}
if [[ "$backend" == "kumo" || "$backend" == "all" ]]; then
  "$scratch/bootstrap/bin/python" -m pip install --disable-pip-version-check --no-deps --target "$scratch/deps" structured-data-models==0.3.0 pyarrow==23.0.1
  "$python" -c 'from sdm import TableTensor; from sdm.models import KumoTabular'
fi
if [[ "$backend" == "tabpfn" || "$backend" == "all" ]]; then
  "$scratch/bootstrap/bin/python" -m pip install --disable-pip-version-check --no-deps --target "$scratch/deps" tabpfn==10.3.0 einops==0.8.2 pydantic-settings==2.16.4 skrub==0.10.1 python-dotenv==1.2.4 typing-inspection==0.4.5 lightgbm==4.6.0
  "$python" -c 'import lightgbm; from tabpfn import TabPFNRegressor; from tabpfn.constants import ModelVersion; assert ModelVersion.V3_5'
fi
if [[ "$backend" != "causilo" && "$backend" != "kumo" && "$backend" != "tabpfn" && "$backend" != "all" ]]; then
  echo "Unsupported backend: $backend" >&2; exit 2
fi
export HF_HUB_OFFLINE=1
"$python" "$tool/benchmarks/inspect_runtime.py" "$output/overlay-runtime.json"
"$python" -m unittest discover -s tests
"$python" -c 'import causilo, torch; from importlib.metadata import version; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,13), "Causilo 1.5.1 requires torch>=2.13"; print({p:version(p) for p in ("causilo","torch","safetensors","huggingface-hub","psutil")})'
if [[ "${1:-}" == "--preflight-only" ]]; then exit 0; fi
if [[ "${1:-}" == "--data-preflight" ]]; then
  "$python" -m tfm_toolkit.tools.decision.regression_prediction_intervals.data_preflight \
    --inventory "$tool/benchmarks/manifest.json" --decisions "$tool/benchmarks/permission-decisions.json" \
    --data /inputs/beyondarena/data --output "$output/data-preflight" \
    --source-commit "$TFM_SOURCE_COMMIT" --request-id "$TFM_REQUEST_ID"
  exit 0
fi
if [[ "$backend" == "all" ]]; then echo 'all is preflight-only' >&2; exit 2; fi
config="$tool/benchmarks/concrete.json"
if [[ "$backend" != "causilo" ]]; then
  config="$tool/benchmarks/concrete-$backend.json"
fi
if [[ "${TFM_CAPTURE_PROFILE:-capture}" == "grid" ]]; then
  config="$tool/benchmarks/concrete-grid-$backend.json"
elif [[ "${TFM_CAPTURE_PROFILE:-capture}" == "serving" ]]; then
  config="$tool/benchmarks/concrete-serving-$backend.json"
fi
weights=/inputs/causilo-weights/data
if [[ "$backend" != "causilo" ]]; then
  weights="$scratch/weights"
  export HF_HOME="$weights" HF_HUB_CACHE="$weights/hub" HF_HUB_OFFLINE=0
  "$python" "$tool/benchmarks/prepare_weights.py" "$config" "$weights"
  export HF_HUB_OFFLINE=1
fi
"$python" -m tfm_toolkit.tools.decision.regression_prediction_intervals.capture \
  --config "$config" --inventory "$tool/benchmarks/manifest.json" \
  --data /inputs/beyondarena/data --weights "$weights" \
  --output "$output/capture" --source-commit "$TFM_SOURCE_COMMIT" --request-id "$TFM_REQUEST_ID"
