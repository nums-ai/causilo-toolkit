#!/usr/bin/env bash
set -euo pipefail

output=$1
arm=${2:-causilo}
mode=${3:-studio}
shift "$(( $# < 3 ? $# : 3 ))"
case "$arm" in
    causilo|kumo) ;;
    *) echo "Expected causilo or kumo" >&2; exit 2 ;;
esac
configurations=()
case "$mode" in
    studio)
        if [[ "$#" == 0 ]]; then
            set -- saugeen/D/short
            if [[ "$arm" == kumo ]]; then
                set -- "$@" bizitobs_application/10S/long
            fi
        fi
        for name in "$@"; do configurations+=(--configuration "$name"); done
        ;;
    pool)
        # An empty selection means the full official manifest. Explicit
        # configuration keys can partition it into shorter Pool allocations.
        for name in "$@"; do configurations+=(--configuration "$name"); done
        ;;
    *) echo "Expected studio or pool" >&2; exit 2 ;;
esac
mkdir -p "$output"
exec >"$output/$arm-$mode.log" 2>&1
if [[ "$mode" == pool ]]; then
    if [[ -z "${TFM_COMMIT:-}" ]]; then
        TFM_COMMIT=$(git rev-parse HEAD 2>/dev/null || true)
    fi
    if [[ ! "$TFM_COMMIT" =~ ^[a-f0-9]{40}$ ]]; then
        echo 'Pass the full submitted toolkit commit as TFM_COMMIT before starting the Pool run.' >&2
        exit 2
    fi
    export TFM_COMMIT
    shard_count=${TFM_POOL_SHARD_COUNT:-8}
    shard_offset=${TFM_POOL_SHARD_OFFSET:-0}
    if [[ ! "$shard_count" =~ ^[1-9][0-9]*$ || ! "$shard_offset" =~ ^(0|[1-9][0-9]*)$ ]] \
        || (( shard_count % 8 != 0 || shard_offset % 8 != 0 || shard_offset + 8 > shard_count )); then
        echo 'Pool shard count and offset must select eight consecutive shards aligned to an eight-shard group.' >&2
        exit 2
    fi
fi
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tfm-forecast.XXXXXXXX")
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
kumo_revision=2285ec9d99b483bf2f6a805e5fece78acb378460
module=tfm_toolkit.tools.context.time_series_forecasting_context

# Keep the registered CUDA torch. Resolve the scientific overlay together so
# NumPy 1.26 from the GIFT scorer never shadows an incompatible SciPy build.
"$uv_bin" pip install --target "$deps" --python "$base" \
    'numpy==1.26.4' 'pandas==2.2.3' 'scipy==1.15.3' 'scikit-learn==1.7.2' \
    'pyarrow==20.0.0' 'gluonts==0.15.1' 'datasets==3.6.0' 'python-dotenv==1.1.1' \
    'toolz==0.12.1' 'packaging==26.4' 'safetensors>=0.8' psutil
if [[ "$arm" == causilo ]]; then
    vendor="git+https://github.com/nums-ai/causilo.git@$causilo_revision"
else
    vendor="git+https://github.com/NVIDIA/structured-data-models.git@$kumo_revision"
fi
"$uv_bin" pip install --target "$deps" --python "$base" --no-deps "$vendor"
for file in src/gift_eval/data.py src/gift_eval/__init__.py src/gift_eval/__about__.py scripts/dataset_configurations.csv results/Seasonal_Naive/all_results.csv; do
    mkdir -p "$gift/$(dirname "$file")"
    curl --fail --silent --show-error --max-time 30 \
        "https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/$gift_revision/$file" -o "$gift/$file"
done
"$base" -c 'import scipy, torch; print(scipy.__version__, torch.__version__, torch.cuda.get_device_name())'
"$base" -m "$module.stage_gift" --gift-repo "$gift" --data-root "$scratch/arrow" \
    "${configurations[@]}" --workers 2
HF_HUB_DISABLE_XET=1 "$base" - "$arm" <<'PYTHON'
import sys
from huggingface_hub import hf_hub_download
from tfm_toolkit.tools.context.time_series_forecasting_context.experiment import CAUSILO_REVISION
from tfm_toolkit.tools.context.time_series_forecasting_context.provider_arms import (
    KUMO_CHECKPOINT_FILE, KUMO_CHECKPOINT_REVISION, KUMO_CHECKPOINT_TAG,
)

if sys.argv[1] == "causilo":
    for name in ("config.json", "model.safetensors"):
        hf_hub_download("nums-ai/causilo-1.5", f"regressor/{name}", revision=CAUSILO_REVISION, token=False)
else:
    for name in ("config.json", KUMO_CHECKPOINT_FILE):
        file = hf_hub_download("nvidia/Kumo-Tabular", name, revision=KUMO_CHECKPOINT_TAG, token=False)
        if KUMO_CHECKPOINT_REVISION not in file.split("/"):
            raise ValueError("The Kumo tag no longer points at the approved benchmark revision")
PYTHON
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
if [[ "$mode" == pool ]]; then
    # The two arms use the same mapped device for each shard. All workers
    # keep complete, ordered replay groups and have separate output folders.
    visible=$("$base" -c 'import torch; print(torch.cuda.device_count())')
    if [[ "$visible" != 8 ]]; then
        echo "The single-node Pool sweep needs exactly eight visible GPUs." >&2
        exit 2
    fi
    IFS=, read -r -a devices <<<"${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
    if [[ "${#devices[@]}" != 8 ]]; then
        echo "The visible CUDA device list does not match the allocation." >&2
        exit 2
    fi
    mkdir -p "$output/official"
    cp -R "$gift/." "$output/official/"
    failed=0
    for replay_arm in reuse no-reuse; do
        mkdir "$output/$replay_arm"
        pids=()
        for index in "${!devices[@]}"; do
            shard=$((shard_offset + index))
            CUDA_VISIBLE_DEVICES="${devices[index]}" "$base" -m "$module.experiment" \
                --gift-repo "$gift" --data-root "$scratch/arrow" --data-revision "$data_revision" \
                --arm "$arm" --device cuda "${configurations[@]}" --batch-size 4 --repeats 3 \
                --group-shard-index "$shard" --group-shard-count "$shard_count" \
                "--$replay_arm" --output "$output/$replay_arm/shard-$shard" \
                >"$output/$replay_arm/shard-$shard.log" 2>&1 &
            pids+=("$!")
        done
        arm_failed=0
        for pid in "${pids[@]}"; do wait "$pid" || arm_failed=1; done
        if [[ "$arm_failed" != 0 ]]; then
            echo "One or more $replay_arm forecast shards failed; inspect individual logs." >&2
            failed=1
        fi
    done
    exit "$failed"
fi

for replay_arm in reuse no-reuse; do
    "$base" -m "$module.experiment" --gift-repo "$gift" --data-root "$scratch/arrow" \
        --data-revision "$data_revision" --arm "$arm" --device cuda \
        "${configurations[@]}" --batch-size "${TFM_PILOT_BATCH_SIZE:-1}" --repeats 3 \
        "--$replay_arm" --output "$output/$replay_arm"
    "$base" -m "$module.gift_eval" --gift-repo "$gift" --data-root "$scratch/arrow" \
        --run "$output/$replay_arm" >"$output/$replay_arm.json"
done
