#!/usr/bin/env bash
#SBATCH --job-name=label-error-smoke
#SBATCH --partition=studio
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail
: "${TFM_CHECKOUT:?set worker-accessible checkout}"
: "${TFM_PYTHON:?set prepared Python interpreter}"
: "${TFM_OUTPUT:?set output cache path}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
cd "$TFM_CHECKOUT"
export PYTHONPATH="$TFM_CHECKOUT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$TFM_PYTHON" -m tfm_toolkit.tools.evaluation.label_error_detection.smoke --output "$TFM_OUTPUT"
