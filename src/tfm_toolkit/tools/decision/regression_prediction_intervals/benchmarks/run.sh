#!/bin/bash
set -euo pipefail
tool=src/tfm_toolkit/tools/decision/regression_prediction_intervals
registry=/opt/tabular-eval/runtime/registry.json
runtime_python=$(/opt/tabular-eval/runtime/controller/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["beyondarena"]["python"])' "$registry")
output=${NUMS_RESULT_DIR:-${RESULT_DIR:-/results}}
mkdir -p "$output"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$PWD/src"
export TFM_SOURCE_COMMIT=${1:?Pass the archived source commit}
export TFM_REQUEST_ID=${2:?Pass the prechosen NUMS request ID}
export TFM_CAPTURE_OUTPUT="$output"
export TFM_RUNTIME_PYTHON="$runtime_python"
export TFM_BACKEND=${4:-causilo}
export TFM_CAPTURE_PROFILE=${3:-capture}
case "$TFM_CAPTURE_PROFILE" in
  capture|preflight|data_preflight|grid|serving) ;;
  *) echo "Unsupported capture profile: $TFM_CAPTURE_PROFILE" >&2; exit 2 ;;
esac
seconds=840
rss=24
worker_args=()
if [[ "${3:-capture}" == "preflight" ]]; then
  seconds=120
  rss=4
  worker_args=(--preflight-only)
elif [[ "${3:-capture}" == "data_preflight" ]]; then
  worker_args=(--data-preflight)
fi
"$runtime_python" -m tfm_toolkit.tools.decision.regression_prediction_intervals.supervise \
  --seconds "$seconds" --rss-gib "$rss" --audit "$output/resource-audit.json" \
  -- bash "$tool/benchmarks/worker.sh" "${worker_args[@]}"
