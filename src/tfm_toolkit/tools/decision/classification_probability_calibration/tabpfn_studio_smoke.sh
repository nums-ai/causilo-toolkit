#!/usr/bin/env bash
# One allocated Studio GPU and three CPUs; the manifest bounds this whole script.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 ARROW_NUM_THREADS=3
runtime=/opt/tabular-eval/runtime
runtime_python="$("$runtime/controller/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["beyondarena"]["python"])' "$runtime/registry.json")"
export PYTHONPATH="$PWD/src"
exec "$runtime_python" -u \
    -m tfm_toolkit.tools.decision.classification_probability_calibration.tabpfn_studio_smoke "$@"
