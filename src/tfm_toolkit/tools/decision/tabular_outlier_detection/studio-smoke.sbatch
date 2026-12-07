#!/usr/bin/env bash
#SBATCH --job-name=outlier-kumo-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:12:00
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${TOOLKIT_CHECKOUT:?Set a worker-accessible isolated checkout before submission}"
cd "$TOOLKIT_CHECKOUT"
mkdir -p results
.venv/bin/python -m tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark --synthetic --route kumo-residual --kumo-size small --device cuda --output results/kumo-smoke-${SLURM_JOB_ID}.json
.venv/bin/python -m tfm_toolkit.tools.decision.tabular_outlier_detection.benchmark --synthetic --route kumo-residual --kumo-size small --device cuda --disable-reuse --output results/kumo-smoke-control-${SLURM_JOB_ID}.json
