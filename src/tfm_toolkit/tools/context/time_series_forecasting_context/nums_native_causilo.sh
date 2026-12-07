#!/usr/bin/env bash
set -euo pipefail

output=$1
mkdir -p "$output"
exec >"$output/causilo-pilot.log" 2>&1
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tfm-causilo.XXXXXXXX")
base=${TFM_PILOT_PYTHON:-/opt/ts-eval/runtime/venv/bin/python}
uv_bin=${TFM_PILOT_UV:-uv}
deps="$scratch/python"
gift="$scratch/gift"
export HF_HOME="$scratch/hf" UV_CACHE_DIR="$scratch/uv"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH="$PWD/src:$deps"
gift_revision=c81dada87a38be2eae3b01042944204c8f949acf
data_revision=30841734ac5cfddbd0c3bad6d09d2b6b32becbb0
causilo_revision=9507adc1a700b8f39a80355f7e18be3eb232b85c
module=tfm_toolkit.tools.context.time_series_forecasting_context

# Keep the registered CUDA torch. Resolve the scientific overlay together so
# NumPy 1.26 from the GIFT scorer never shadows an incompatible SciPy build.
"$uv_bin" pip install --target "$deps" --python "$base" \
    'numpy==1.26.4' 'pandas==2.2.3' 'scipy==1.15.3' 'scikit-learn==1.7.2' \
    'pyarrow==20.0.0' 'gluonts==0.15.1' 'datasets==3.6.0' 'python-dotenv==1.1.1' \
    'toolz==0.12.1' 'packaging==26.4' 'safetensors>=0.8' psutil
"$uv_bin" pip install --target "$deps" --python "$base" --no-deps \
    "git+https://github.com/nums-ai/causilo.git@$causilo_revision"
for file in src/gift_eval/data.py src/gift_eval/__init__.py src/gift_eval/__about__.py scripts/dataset_configurations.csv; do
    mkdir -p "$gift/$(dirname "$file")"
    curl --fail --silent --show-error --max-time 30 \
        "https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/$gift_revision/$file" -o "$gift/$file"
done
"$base" -c 'import causilo, scipy, torch; print(scipy.__version__, torch.__version__, torch.cuda.get_device_name())'
"$base" -m "$module.stage_gift" --gift-repo "$gift" --data-root "$scratch/arrow" \
    --configuration saugeen/D/short --workers 2
HF_HUB_DISABLE_XET=1 "$base" - <<'PYTHON'
from huggingface_hub import hf_hub_download
from tfm_toolkit.tools.context.time_series_forecasting_context.experiment import CAUSILO_REVISION

for name in ("config.json", "model.safetensors"):
    hf_hub_download("nums-ai/causilo-1.5", f"regressor/{name}", revision=CAUSILO_REVISION, token=False)
PYTHON
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
for mode in reuse no-reuse; do
    "$base" -m "$module.experiment" --gift-repo "$gift" --data-root "$scratch/arrow" \
        --data-revision "$data_revision" --arm causilo --device cuda \
        --configuration saugeen/D/short --batch-size 1 --repeats 3 "--$mode" --output "$output/$mode"
    "$base" -m "$module.gift_eval" --gift-repo "$gift" --data-root "$scratch/arrow" \
        --run "$output/$mode" >"$output/$mode.json"
done
