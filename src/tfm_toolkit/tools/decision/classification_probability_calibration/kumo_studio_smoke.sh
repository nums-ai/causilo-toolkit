#!/usr/bin/env bash
# Run only in an allocated tabular-eval-runtime:v1 job; the manifest bounds setup too.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
runtime=/opt/tabular-eval/runtime
runtime_python="$("$runtime/controller/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["beyondarena"]["python"])' "$runtime/registry.json")"
export PYTHONPATH="$PWD/src"
exec "$runtime_python" -u \
    -m tfm_toolkit.tools.decision.classification_probability_calibration.kumo_studio_smoke "$@"
