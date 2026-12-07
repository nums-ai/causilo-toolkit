#!/usr/bin/env bash
# NUMS Studio recipe: committed code and a versioned shared environment.
set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-10}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${TMPDIR:-/tmp}/label-error-hf"
TFM_RUNTIME=/opt/tabular-eval/runtime/controller/bin/python
TFM_DEPS="${TMPDIR:-/tmp}/label-error-python"
TFM_RESULT="${NUMS_RESULT_DIR:-${RESULT_DIR:-/results}}"
mkdir -p "$TFM_RESULT"
"$TFM_RUNTIME" -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
# Install only the small independent model package, reusing scientific/runtime
# dependencies already provided by the immutable shared image.
"$TFM_RUNTIME" -m pip install --no-deps --target "$TFM_DEPS" causilo==1.5.1
export PYTHONPATH="$TFM_DEPS:$PYTHONPATH"
"$TFM_RUNTIME" -m tfm_toolkit.tools.evaluation.label_error_detection.smoke \
    --output "$TFM_RESULT/smoke-cache.json"
"$TFM_RUNTIME" -m pip freeze > "$TFM_RESULT/runtime-freeze.txt"
