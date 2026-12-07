#!/bin/bash
#SBATCH --job-name=tfm-causilo-portable
#SBATCH --gres=gpu:1
#SBATCH --mem=12G
#SBATCH --time=00:18:00
set -euo pipefail

# Submit a copy with the exact reviewed toolkit commit substituted below.
toolkit_commit=REPLACE_WITH_TOOLKIT_COMMIT
pilot_arm=causilo
[[ "$toolkit_commit" =~ ^[a-f0-9]{40}$ ]] || { echo "Set the 40-character toolkit commit." >&2; exit 2; }
output=${NUMS_RESULT_DIR:?Studio result directory is missing}
exec >"$output/bootstrap.log" 2>&1
scratch=$(mktemp -d "${TMPDIR:-/tmp}/tfm-portable.XXXXXXXX")
export UV_CACHE_DIR="$scratch/uv-cache" UV_PYTHON_INSTALL_DIR="$scratch/uv-python"
export UV_CONCURRENT_DOWNLOADS=3 UV_CONCURRENT_INSTALLS=2
git init -q "$scratch/source"
git -C "$scratch/source" fetch --depth=1 https://github.com/nums-ai/tfm-toolkit.git "$toolkit_commit"
git -C "$scratch/source" checkout -q --detach FETCH_HEAD
test "$(git -C "$scratch/source" rev-parse HEAD)" = "$toolkit_commit"
export TFM_COMMIT="$toolkit_commit"

registered=/opt/ts-eval/runtime/venv/bin/python
if [[ -x "$registered" ]] && command -v uv >/dev/null; then
    export TFM_PILOT_PYTHON="$registered" TFM_PILOT_UV=$(command -v uv)
else
    # The same pinned uv bootstrap as the registered ts-eval environment.
    curl --fail --silent --show-error --location --max-time 90 \
        https://github.com/astral-sh/uv/releases/download/0.12.23/uv-x86_64-unknown-linux-gnu.tar.gz \
        -o "$scratch/uv.tgz"
    printf '%s  %s\n' 9167d72b3319674b6303c4cbe071854bba13ebdf3d76b1a7cbdc175471fb66d6 "$scratch/uv.tgz" | sha256sum -c -
    tar -xzf "$scratch/uv.tgz" -C "$scratch" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
    export TFM_PILOT_UV="$scratch/uv"
    "$TFM_PILOT_UV" venv --python 3.12 "$scratch/venv"
    export TFM_PILOT_PYTHON="$scratch/venv/bin/python"
    "$TFM_PILOT_UV" pip install --python "$TFM_PILOT_PYTHON" \
        --extra-index-url https://download.pytorch.org/whl/cu130 'torch==2.14.1+cu130'
fi
cd "$scratch/source"
bash src/tfm_toolkit/tools/context/time_series_forecasting_context/nums_native_causilo.sh "$output" "$pilot_arm"
