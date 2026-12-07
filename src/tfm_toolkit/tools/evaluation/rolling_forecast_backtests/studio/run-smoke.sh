#!/bin/bash
set -euo pipefail
# Independent overlay; never alter the registered runtime or source environments.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$PWD/src:${TMPDIR}/model-overlay"
export HF_HUB_OFFLINE=1
PY=/opt/ts-eval/runtime/venv/bin/python
/usr/local/bin/uv pip install --python "$PY" --no-deps --target "${TMPDIR}/model-overlay" \
  causilo==1.5.1 scikit-learn==1.9.1 joblib==1.6.0 threadpoolctl==3.8.0 \
  safetensors==0.9.0rc1 psutil==7.2.2
"$PY" -m unittest discover -s tests -p test_rolling_forecast_backtests.py
"$PY" -m tfm_toolkit.tools.evaluation.rolling_forecast_backtests.model_smoke \
  --output /results/model-smoke.json --checkpoint-root /inputs/model "$@"
