#!/bin/bash
# Managed Studio: timeout900, one GPU. Pool: timeout14400, eight GPUs.
# Source, request and mode arguments are required by the documented submission.
set -euo pipefail
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
ATTRIBUTION_TMP_ROOT="${TMPDIR:-/tmp}"
export TMPDIR="$ATTRIBUTION_TMP_ROOT/tfm-attribution-${3:?Pass the exact NUMS request ID}"
mkdir -p "$TMPDIR"
export HF_HOME="$TMPDIR/hf"
export UV_CACHE_DIR="$TMPDIR/uv"
export XDG_CACHE_HOME="$TMPDIR/cache"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/torchinductor"
export TRITON_CACHE_DIR="$TMPDIR/triton"
PY=/opt/ts-eval/runtime/venv/bin/python
export PYTHONPATH="$PWD/src:$TMPDIR/attribution-deps"
OUTPUT_DIR="${NUMS_RESULT_DIR:-${RESULT_DIR:-/results/output}}"
mkdir -p "$OUTPUT_DIR"
ATTRIBUTION_RUN_MODE="${4:-pilot}"
ATTRIBUTION_REQUIREMENTS=src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/requirements-benchmark.lock
ATTRIBUTION_SDK=(causilo==1.5.1)
case "$ATTRIBUTION_RUN_MODE" in
  kumo|kumo-fixed256) ATTRIBUTION_SDK=(structured-data-models==0.3.0) ;;
  tabpfn|tabpfn-fixed256) ATTRIBUTION_SDK=(tabpfn==10.3.0)
    ATTRIBUTION_REQUIREMENTS=src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/requirements-tabpfn.lock ;;
  fast-backends|tabarena-fast-backends) ATTRIBUTION_SDK=(structured-data-models==0.3.0 tabpfn==10.3.0)
    ATTRIBUTION_REQUIREMENTS=src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/requirements-tabpfn.lock ;;
  synthetic|data-preflight|data-preflight-all) ATTRIBUTION_SDK=() ;;
  pilot|precision|fixed32|fixed256|pool-causilo|pool-causilo-exact|tabarena-pilot) ;;
  *) echo "Unknown attribution run mode" >&2; exit 2 ;;
esac
uv pip install --python "$PY" --target "$TMPDIR/attribution-deps" \
  -r "$ATTRIBUTION_REQUIREMENTS"
uv pip install --python "$PY" --target "$TMPDIR/attribution-deps" --no-deps "${ATTRIBUTION_SDK[@]}" .
"$PY" - <<'PY'
import importlib.metadata as metadata
import json, os
from pathlib import Path
names = {distribution.metadata.get('Name') for distribution in metadata.distributions()}
versions = {name: metadata.version(name) for name in names if name}
output = Path(os.environ.get('NUMS_RESULT_DIR') or os.environ.get('RESULT_DIR') or '/results/output')
(output / 'environment-versions.json').write_text(json.dumps(versions, indent=2, sort_keys=True))
PY
"$PY" -m unittest discover -s tests
if [[ "$ATTRIBUTION_RUN_MODE" == tabarena-fast-backends ]]; then
  ATTRIBUTION_STATUS=0
  for ATTRIBUTION_BACKEND_NAME in kumo tabpfn; do
    if ATTRIBUTION_OPTIONS="$("$PY" - "$ATTRIBUTION_BACKEND_NAME" "$1" "$2" "$3" <<'PY'
import json, sys
import torch
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.execution import verify_source, execution_identity
from tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.model_smoke import _backend_options, _tabpfn_options, BACKEND_PACKAGES
from importlib.metadata import version
name, commit, fingerprint, request = sys.argv[1:]
verify_source(commit, fingerprint)
execution_identity("studio", request)
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Official backend pilot requires one allocated CUDA device.")
package, expected = BACKEND_PACKAGES[name]
if version(package) != expected:
    raise RuntimeError("Backend package differs from its pinned pilot version.")
options = _backend_options(name, "{}")
if name == "tabpfn":
    options = _tabpfn_options(options)
options["native_batch_rows"] = 256
print(json.dumps(options))
PY
)"; then
      if "$PY" -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.tabarena_benchmark \
        --backend "$ATTRIBUTION_BACKEND_NAME" --dataset airfoil_self_noise --dataset maternal_health_risk \
        --queries 1 --repeats 1 --batch-size 256 --backend-options "$ATTRIBUTION_OPTIONS" \
        --commit "${1:?}" --source-sha256 "${2:?}" --execution-id "${3:?}" \
        --output "$OUTPUT_DIR/$ATTRIBUTION_BACKEND_NAME-tabarena-pilot.json"; then
        :
      else
        ATTRIBUTION_STATUS=1
      fi
    else
      ATTRIBUTION_STATUS=1
    fi
  done
  exit "$ATTRIBUTION_STATUS"
fi
if [[ "$ATTRIBUTION_RUN_MODE" == fast-backends ]]; then
  ATTRIBUTION_STATUS=0
  for ATTRIBUTION_BACKEND_NAME in kumo tabpfn; do
    if "$PY" -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.model_smoke \
      --backend "$ATTRIBUTION_BACKEND_NAME" --batch-size 256 --native-batch-rows 256 \
      --budget 32 --repeats 5 --commit "${1:?}" --source-sha256 "${2:?}" \
      --execution-id "${3:?}" --output "$OUTPUT_DIR/$ATTRIBUTION_BACKEND_NAME-fixed256.json"; then
      :
    else
      ATTRIBUTION_STATUS=1
    fi
  done
  exit "$ATTRIBUTION_STATUS"
fi
ATTRIBUTION_RUN_MODE="${4:-pilot}"
ATTRIBUTION_ARGS=()
ATTRIBUTION_OUTPUT_ARGS=(--output "$OUTPUT_DIR/model-smoke.json")
case "$ATTRIBUTION_RUN_MODE" in
  pilot) ATTRIBUTION_ENTRY=model_smoke ;;
  precision) ATTRIBUTION_ENTRY=precision_diagnostic ;;
  fixed32) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--native-batch-rows 32) ;;
  fixed256) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--native-batch-rows 256) ;;
  kumo) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--backend kumo --batch-size 1 --budget 16 --repeats 1) ;;
  tabpfn) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--backend tabpfn --batch-size 1 --budget 16 --repeats 1) ;;
  kumo-fixed256) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--backend kumo --batch-size 256 --native-batch-rows 256) ;;
  tabpfn-fixed256) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--backend tabpfn --batch-size 256 --native-batch-rows 256) ;;
  tabarena-pilot) ATTRIBUTION_ENTRY=tabarena_benchmark
    ATTRIBUTION_ARGS=(--backend causilo --dataset airfoil_self_noise --dataset maternal_health_risk
      --queries 1 --repeats 1 --batch-size 256
      --backend-options '{"n_estimators":1,"model_version":"1.5","use_kv_cache":true,"retain_preprocessing":true,"native_batch_rows":256}')
    ATTRIBUTION_OUTPUT_ARGS=(--output "$OUTPUT_DIR/tabarena-pilot.json") ;;
  data-preflight|data-preflight-all) ATTRIBUTION_ENTRY=data_preflight
    ATTRIBUTION_OUTPUT_ARGS=(--output "$OUTPUT_DIR/input-preflight.json")
    if [[ "$ATTRIBUTION_RUN_MODE" == data-preflight ]]; then
      ATTRIBUTION_ARGS=(--dataset airfoil_self_noise --dataset maternal_health_risk)
    fi ;;
  synthetic) ATTRIBUTION_ENTRY=benchmark
    ATTRIBUTION_ARGS=(--queries 4 --repeats 3 --execution-target studio)
    ATTRIBUTION_OUTPUT_ARGS=(--output "$OUTPUT_DIR/synthetic-audit.json") ;;
  pool-causilo|pool-causilo-exact) ATTRIBUTION_ENTRY=pool_benchmark
    ATTRIBUTION_OUTPUT_ARGS=(--output-directory "$OUTPUT_DIR/causilo-benchmark")
    ATTRIBUTION_ARGS=(--backend causilo --batch-size 256 --queries 32 --repeats 20
      --backend-options '{"n_estimators":1,"model_version":"1.5","use_kv_cache":true,"retain_preprocessing":true,"native_batch_rows":256}')
    if [[ "$ATTRIBUTION_RUN_MODE" == pool-causilo-exact ]]; then
      ATTRIBUTION_ARGS+=(--oracle-only --exact-only)
      ATTRIBUTION_OUTPUT_ARGS=(--output-directory "$OUTPUT_DIR/causilo-exact-oracles")
    fi ;;
  *) echo "Unknown attribution run mode" >&2; exit 2 ;;
esac
"$PY" -m "tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.$ATTRIBUTION_ENTRY" \
  --commit "${1:?Pass the full committed source revision}" \
  --source-sha256 "${2:?Pass the committed Python source fingerprint}" \
  --execution-id "${3:?Pass the NUMS request ID}" "${ATTRIBUTION_OUTPUT_ARGS[@]}" "${ATTRIBUTION_ARGS[@]}"

if [[ "$ATTRIBUTION_RUN_MODE" == tabpfn ]]; then
  "$PY" -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.benchmark \
    --queries 4 --repeats 3 --commit "${1:?}" --source-sha256 "${2:?}" \
    --execution-target studio --execution-id "${3:?}" \
    --output "$OUTPUT_DIR/synthetic-audit.json"
fi
