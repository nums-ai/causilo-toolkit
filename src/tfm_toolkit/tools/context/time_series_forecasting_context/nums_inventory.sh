#!/usr/bin/env bash
set -euo pipefail
output=$1
mkdir -p "$output"
base=/opt/ts-eval/runtime/venv/bin/python
cpus=$("$base" -c 'import os; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:2])))')
if [[ ${TFM_INVENTORY_BOUNDED:-} != yes ]]; then
    export TFM_INVENTORY_BOUNDED=yes
    exec taskset -c "$cpus" bash "$0" "$output"
fi
ulimit -v 8388608
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
export PIP_NO_CACHE_DIR=1
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tfm-inventory.XXXXXXXX")
export HF_HOME="$scratch/hf"
export PYTHONPATH="$PWD/src"
revision=c81dada87a38be2eae3b01042944204c8f949acf
gift="$scratch/gift"
"$base" -m venv "$scratch/venv"
py="$scratch/venv/bin/python"
"$py" -m pip install 'numpy==1.26.4' 'pandas==2.2.3' 'pyarrow==20.0.0' \
    'gluonts==0.15.1' 'datasets==3.6.0' 'python-dotenv==1.1.1' 'toolz==0.12.1' 'packaging==26.4'
for file in src/gift_eval/data.py src/gift_eval/__init__.py src/gift_eval/__about__.py scripts/dataset_configurations.csv; do
    mkdir -p "$gift/$(dirname "$file")"
    curl --fail --silent --show-error --max-time 30 \
        "https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/$revision/$file" -o "$gift/$file"
done
module=tfm_toolkit.tools.context.time_series_forecasting_context
"$py" -m "$module.stage_gift" --gift-repo "$gift" --data-root "$scratch/arrow" --workers 2
"$py" -m "$module.inventory" --gift-repo "$gift" --data-root "$scratch/arrow" \
    --output "$output/official-window-inventory.json"
