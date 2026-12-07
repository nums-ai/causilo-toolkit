#!/usr/bin/env bash
# See README.md for the managed Studio submission and CPU report commands.
set -euo pipefail
backend=${1:-causilo}
case "$backend" in
    causilo|kumo) ;;
    *) echo "Unsupported pilot backend: $backend" >&2; exit 2 ;;
esac
tool=src/tfm_toolkit/tools/interpretation/global_feature_importance
out=/results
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
    "$python" -m unittest discover -s tests -p 'test_global*'
    "$python" -m tfm_toolkit.tools.interpretation.global_feature_importance.benchmark --seeds 30 --baselines > "$out/exact.json"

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
else
    export HF_HUB_CACHE="$scratch/hf"
    uv pip install --python "$python" --target "$scratch/deps" --no-deps structured-data-models==0.3.0 pyarrow
    "$python" -c 'import torch; assert torch.cuda.is_available(); import sdm'
fi
m=tfm_toolkit.tools.interpretation.global_feature_importance
"$python" -m "$m.smoke" --backend "$backend" --device cuda > "$out/$backend-smoke.json"
"$python" -m "$m.tabarena" run --backend "$backend" --device cuda --task 363621 --max-splits 1 --output "$out/$backend-pilot"
"$python" -m "$m.tabarena" report "$out/$backend-pilot" --verify-predictions > "$out/$backend-report.json"
