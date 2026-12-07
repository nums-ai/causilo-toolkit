#!/usr/bin/env bash
# PREPARED, not submitted. Provider runtimes and frozen config are caller inputs.
# NUMS resource profile is selected by `nums submit --gpus 8 --manifest PATH`.
# Custom scheduler CPU/RAM/time overrides are unsupported; pool.py checks profile.
set -euo pipefail
if (( $# == 0 )); then
  echo 'Usage: pool.sh --config PATH --plan PATH [--seconds REMAINING]' >&2
  exit 2
fi
pool_output="${RESULT_DIR:-${NUMS_RESULT_DIR:-}}"
: "${pool_output:?NUMS must supply RESULT_DIR or NUMS_RESULT_DIR}"
runtime=/opt/tabular-eval/runtime
controller="$runtime/controller/bin/python"
python="$($controller -c 'import json; print(json.load(open("/opt/tabular-eval/runtime/registry.json"))["beyondarena"]["python"])')"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Includes interpreter/import startup. No setup/download stage is hidden here.
exec timeout --signal=TERM --kill-after=30s 8h "$python" -u \
  -m tfm_toolkit.tools.decision.classification_probability_calibration.pool run \
  "$@" --output "$pool_output"
