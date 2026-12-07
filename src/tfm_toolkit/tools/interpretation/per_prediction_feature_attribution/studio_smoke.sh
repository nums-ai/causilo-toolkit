#!/bin/bash
# Launch with nums submit --target studio --gpus 1; whole command limited to 900s.
set -euo pipefail
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export HF_HOME="${TMPDIR:?}/hf"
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
ATTRIBUTION_SDK=causilo==1.5.1
case "$ATTRIBUTION_RUN_MODE" in
  kumo) ATTRIBUTION_SDK=structured-data-models==0.3.0 ;;
  tabpfn) ATTRIBUTION_SDK=tabpfn==10.3.0
    ATTRIBUTION_REQUIREMENTS=src/tfm_toolkit/tools/interpretation/per_prediction_feature_attribution/requirements-tabpfn.lock ;;
esac
uv pip install --python "$PY" --target "$TMPDIR/attribution-deps" \
  -r "$ATTRIBUTION_REQUIREMENTS"
uv pip install --python "$PY" --target "$TMPDIR/attribution-deps" --no-deps "$ATTRIBUTION_SDK" .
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
ATTRIBUTION_RUN_MODE="${4:-pilot}"
ATTRIBUTION_ARGS=()
case "$ATTRIBUTION_RUN_MODE" in
  pilot) ATTRIBUTION_ENTRY=model_smoke ;;
  precision) ATTRIBUTION_ENTRY=precision_diagnostic ;;
  fixed32) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--native-batch-rows 32) ;;
  fixed256) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--native-batch-rows 256) ;;
  kumo) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--backend kumo --batch-size 1 --budget 16 --repeats 1) ;;
  tabpfn) ATTRIBUTION_ENTRY=model_smoke; ATTRIBUTION_ARGS=(--backend tabpfn --batch-size 1 --budget 16 --repeats 1) ;;
  *) echo "Mode must be pilot, precision, fixed32, fixed256, kumo, or tabpfn" >&2; exit 2 ;;
esac
"$PY" -m "tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.$ATTRIBUTION_ENTRY" \
  --commit "${1:?Pass the full committed source revision}" \
  --source-sha256 "${2:?Pass the committed Python source fingerprint}" \
  --execution-id "${3:?Pass the NUMS request ID}" --output "$OUTPUT_DIR/model-smoke.json" "${ATTRIBUTION_ARGS[@]}"
