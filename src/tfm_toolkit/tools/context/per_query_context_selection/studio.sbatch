#!/usr/bin/env bash
#SBATCH --job-name=context-selection
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
: "${TFM_CHECKOUT:?Set TFM_CHECKOUT to the isolated worker-accessible checkout}"
: "${TFM_PYTHON:?Set TFM_PYTHON to the approved Causilo Python environment}"
: "${TFM_OUTPUT:?Set TFM_OUTPUT to a fresh output directory}"
cd "$TFM_CHECKOUT"
export PYTHONPATH="$TFM_CHECKOUT/src:$TFM_CHECKOUT/runtime${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export HF_HUB_OFFLINE=1
export HF_HUB_CACHE=/home/dooho/.cache/huggingface/hub
exec "$TFM_PYTHON" -u -m tfm_toolkit.tools.context.per_query_context_selection.gpu_benchmark \
  --backend causilo --device cuda --output "$TFM_OUTPUT" "$@"
