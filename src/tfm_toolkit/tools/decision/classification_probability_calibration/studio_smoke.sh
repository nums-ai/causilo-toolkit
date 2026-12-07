#!/usr/bin/env bash
# Run from the committed project in the approved tabular-eval-runtime:v1 image.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
runtime=/opt/tabular-eval/runtime
registry="$runtime/registry.json"
runtime_python="$("$runtime/controller/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["beyondarena"]["python"])' "$registry")"
scratch="$(mktemp -d /tmp/tfm-calibration-runtime.XXXXXX)"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if ! "$runtime_python" -c 'from importlib.metadata import version; assert version("scikit-learn")=="1.9.1" and version("scipy")=="1.18.1"'; then
    "$runtime_python" -m pip install --quiet --target "$scratch/calibration-deps" \
        'numpy>=1.26' 'pandas>=2.2' 'scipy==1.18.1' 'scikit-learn==1.9.1'
    export PYTHONPATH="$scratch/calibration-deps:$PYTHONPATH"
fi
export HF_HUB_CACHE=/inputs/causilo-weights/data/hub HF_HUB_OFFLINE=1
# The committed manifest bounds this entire script, including dependency setup.
exec "$runtime_python" -u \
    -m tfm_toolkit.tools.decision.classification_probability_calibration.studio_smoke
