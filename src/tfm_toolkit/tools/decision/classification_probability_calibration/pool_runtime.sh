#!/usr/bin/env bash
# Eight allocated NUMS Pool GPUs; final two hours are reserved for CPU replay.
# No submission or image mutation occurs here; the same allocation retains data.
set -euo pipefail
runtime=/opt/tabular-eval/runtime
if [[ "${TFM_CALIBRATION_POOL_BOUNDED:-0}" != 1 ]]; then
    started="$("$runtime/controller/bin/python" -c 'import time; print(time.monotonic())')"
    # This bounds controller selection, overlay setup, pilots and capture together.
    exec timeout --signal=TERM --kill-after=30s 28770s \
        env TFM_CALIBRATION_POOL_BOUNDED=1 TFM_CALIBRATION_POOL_STARTED_MONOTONIC="$started" \
        bash "$0" "$@"
fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 ARROW_NUM_THREADS=4
runtime_python="$("$runtime/controller/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["beyondarena"]["python"])' "$runtime/registry.json")"
export PYTHONPATH="$PWD/src"
exec "$runtime_python" -u \
    -m tfm_toolkit.tools.decision.classification_probability_calibration.pool_runtime "$@"
