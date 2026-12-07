#!/bin/bash
# Launch with nums submit --target studio --gpus 1; whole command limited to 900s.
set -euo pipefail
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export HF_HOME="${TMPDIR:?}/hf"
export UV_CACHE_DIR="$TMPDIR/uv"
PY=/opt/ts-eval/runtime/venv/bin/python
export PYTHONPATH="$PWD/src:$TMPDIR/attribution-deps"
uv pip install --python "$PY" --target "$TMPDIR/attribution-deps" --no-deps causilo==1.5.1
"$PY" -m unittest discover -s tests
OUTPUT_DIR="${NUMS_RESULT_DIR:-${RESULT_DIR:-/results/output}}"
mkdir -p "$OUTPUT_DIR"
"$PY" -m tfm_toolkit.tools.interpretation.per_prediction_feature_attribution.model_smoke \
  --commit "${1:?Pass the committed source revision}" --output "$OUTPUT_DIR/model-smoke.json"
