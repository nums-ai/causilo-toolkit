#!/usr/bin/env bash
# See README.md for the managed Studio submission and CPU report commands.
set -euo pipefail
backend=${1:-causilo}
mode=${2:-pilot}
case "$mode" in
    pilot|full) ;;
    *) echo "Expected pilot or full, got: $mode" >&2; exit 2 ;;
esac
case "$backend" in
    causilo|kumo|tabpfn) ;;
    *) echo "Unsupported backend: $backend" >&2; exit 2 ;;
esac
tool=src/tfm_toolkit/tools/interpretation/global_feature_importance
out="${RESULT_DIR:-/results}"
scratch="$(mktemp -d)"
runtime=/opt/tabular-eval/runtime
controller="$runtime/controller/bin/python"
python="$("$controller" -c 'import json; print(json.load(open("/opt/tabular-eval/runtime/registry.json"))["tabarena"]["python"])')"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export UV_CACHE_DIR="$scratch/uv-cache"

uv pip install --python "$python" --target "$scratch/deps" -r "$tool/requirements-benchmark.txt"
uv pip install --python "$python" --target "$scratch/deps" --no-deps .
export PYTHONPATH="$PWD/src:$scratch/deps"
if [[ "$backend" == causilo ]]; then
    uv pip install --python "$python" --target "$scratch/deps" --no-deps causilo==1.5.1
    if [[ "$mode" == pilot ]]; then
        "$python" -m unittest discover -s tests -p 'test_global*'
        "$python" -m tfm_toolkit.tools.interpretation.global_feature_importance.benchmark --seeds 30 --baselines > "$out/exact.json"
    fi

    revision=4ca2275bae85014a19422e8c18fcf8f24c5c14e1
    cache="$scratch/hf"
    snapshot="$cache/models--nums-ai--causilo-1.5/snapshots/$revision"
    for task in classifier regressor; do
        model_file="$(find -L /inputs/causilo -path "*/$task/model.safetensors" -type f -print -quit)"
        test -n "$model_file"
        mkdir -p "$snapshot/$task"
        ln -s "$model_file" "$snapshot/$task/model.safetensors"
        ln -s "$(dirname "$model_file")/config.json" "$snapshot/$task/config.json"
    done
    export HF_HUB_CACHE="$cache" HF_HUB_OFFLINE=1
    if ! "$python" -c 'import torch; assert torch.cuda.is_available(); import causilo'; then
        uv pip install --python "$python" --target "$scratch/deps" causilo==1.5.1
    fi
elif [[ "$backend" == kumo ]]; then
    export HF_HUB_CACHE="$scratch/hf"
    uv pip install --python "$python" --target "$scratch/deps" --no-deps structured-data-models==0.3.0 pyarrow
    "$python" -c 'import torch; assert torch.cuda.is_available(); import sdm'
    "$python" - "$HF_HUB_CACHE" <<'PYKUMO'
import sys
from pathlib import Path
from tfm_toolkit.tools.interpretation.global_feature_importance.model_modes import prepare_kumo_cache

prepare_kumo_cache(Path(sys.argv[1]))
PYKUMO
    export HF_HUB_OFFLINE=1
else
    : "${TABPFN_GFI_CHECKPOINT:?Provide an approved, read-only TabPFN 3.5 checkpoint}"
    export HF_HUB_OFFLINE=1
    uv pip install --python "$python" --target "$scratch/deps" tabpfn==9.0.0
fi
m=tfm_toolkit.tools.interpretation.global_feature_importance
if [[ "$mode" == pilot ]]; then
    "$python" -m "$m.smoke" --backend "$backend" --device cuda > "$out/$backend-smoke.json"
    "$python" -m "$m.tabarena" run --backend "$backend" --device cuda --task 363621 --max-splits 1 --output "$out/$backend-pilot"
    "$python" -m "$m.tabarena" report "$out/$backend-pilot" --verify-predictions > "$out/$backend-report.json"
    exit
fi

gpu_count="$("$python" -c 'import torch; print(torch.cuda.device_count())')"
if [[ "$gpu_count" != 8 ]]; then
    echo "The single-node Pool benchmark expects 8 visible GPUs, got $gpu_count" >&2
    exit 1
fi
# Keep the scheduler's GPU identifiers when it supplies a filtered device list.
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
if [[ "${#devices[@]}" != "$gpu_count" ]]; then
    echo "CUDA_VISIBLE_DEVICES does not match the allocated GPU count" >&2
    exit 1
fi

# Stop before fanning out if the Pool image, checkpoint or GPU cannot run the model.
CUDA_VISIBLE_DEVICES="${devices[0]}" timeout --kill-after=1m 15m \
    "$python" -m "$m.smoke" --backend "$backend" --device cuda > "$out/$backend-smoke.json"

root="$out/$backend"
mkdir -p "$root"
pids=()
shards=()
for shard in "${!devices[@]}"; do
    shards+=("$root/shard-$shard")
    CUDA_VISIBLE_DEVICES="${devices[$shard]}" "$python" -m "$m.tabarena" run \
        --backend "$backend" --device cuda --shards "$gpu_count" --shard "$shard" \
        --output "${shards[$shard]}" --retry-failed > "$root/shard-$shard.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
"$python" -m "$m.tabarena" report "${shards[@]}" --verify-predictions > "$out/$backend-report.json"
exit "$status"
