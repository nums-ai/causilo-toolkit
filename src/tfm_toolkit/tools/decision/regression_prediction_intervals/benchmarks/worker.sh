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
  --target "$scratch/deps" MAPIE==1.6.0 numpy==2.5.5 pandas==2.3.3 \
  scikit-learn==1.9.1 scipy==1.18.1
"$scratch/bootstrap/bin/python" -m pip install --disable-pip-version-check \
  --no-deps --target "$scratch/deps" causilo==1.5.1
export PYTHONPATH="$scratch/deps:$PWD/src"
export HF_HUB_OFFLINE=1
"$python" "$tool/benchmarks/inspect_runtime.py" "$output/overlay-runtime.json"
"$python" -m unittest discover -s tests
"$python" -c 'import causilo, torch; from importlib.metadata import version; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,13), "Causilo 1.5.1 requires torch>=2.13"; print({p:version(p) for p in ("causilo","torch","safetensors","huggingface-hub","psutil")})'
if [[ "${1:-}" == "--preflight-only" ]]; then exit 0; fi
"$python" -m tfm_toolkit.tools.decision.regression_prediction_intervals.capture \
  --config "$tool/benchmarks/concrete.json" --inventory "$tool/benchmarks/manifest.json" \
  --data /inputs/beyondarena/data --weights /inputs/causilo-weights/data \
  --output "$output/capture" --source-commit "$TFM_SOURCE_COMMIT" --request-id "$TFM_REQUEST_ID"
