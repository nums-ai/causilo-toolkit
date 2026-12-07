#!/usr/bin/env bash
# Managed Studio packages this committed source under /workspace and retains /results.
set -euo pipefail
ROOT=/opt/tabular-eval/runtime
CONTROLLER="$ROOT/controller/bin/python"
PY=$("$CONTROLLER" -c 'import json; print(json.load(open("/opt/tabular-eval/runtime/registry.json"))["tabarena"]["python"])')
export PYTHONPATH="$PWD/src:${TMPDIR:?}/imputation-deps"
uv pip install --python "$PY" --target "$TMPDIR/imputation-deps" --no-deps causilo==1.5.1
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
"$PY" -c 'import causilo, torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
"$PY" -m unittest discover -s tests
WEIGHTS=$(find /inputs/checkpoints/data -type f -path '*/regressor/model.safetensors' -print -quit)
test -n "$WEIGHTS"
CHECKPOINT_ROOT=$(dirname "$(dirname "$WEIGHTS")")
"$PY" -m tfm_toolkit.tools.data.missing_value_imputation.benchmark --backend causilo --device cuda --checkpoint-root "$CHECKPOINT_ROOT" --repeats 3 --output /results/causilo-smoke.json
