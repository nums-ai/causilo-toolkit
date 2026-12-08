#!/usr/bin/env bash
set -euo pipefail
source_revision=${1:?Pass the immutable submitted toolkit commit}
[[ "$source_revision" =~ ^[0-9a-f]{40}$ ]]
arm=${3:-causilo}
case "$arm" in
  causilo) sklearn_version=1.9.1; vendor='causilo@git+https://github.com/nums-ai/causilo.git@9507adc1a700b8f39a80355f7e18be3eb232b85c' ;;
  kumo) sklearn_version=1.7.2; vendor='structured-data-models@git+https://github.com/NVIDIA/structured-data-models.git@2285ec9d99b483bf2f6a805e5fece78acb378460' ;;
  *) exit 2 ;;
esac
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/src:${TMPDIR}/native-overlay"
PY=/opt/ts-eval/runtime/venv/bin/python
/usr/local/bin/uv pip install --python "$PY" --no-deps --target "${TMPDIR}/native-overlay" \
  "$vendor"
/usr/local/bin/uv pip install --python "$PY" --target "${TMPDIR}/native-overlay" \
  -r src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/reference-requirements.txt \
  pyarrow-hotfix==0.7 toolz==0.12.1 fsspec==2023.10.0 dill==0.3.8 multiprocess==0.70.16 \
  "scikit-learn==$sklearn_version" joblib==1.6.0 threadpoolctl==3.8.0 safetensors==0.9.0rc1 psutil==7.2.2
# Read the independently maintained, hash-pinned context dependency at runtime.
# It is never merged into this tool's source tree.
dependency_root="${TMPDIR}/forecast-context-dependency"
git init "$dependency_root"
git -C "$dependency_root" fetch --depth=1 https://github.com/nums-ai/tfm-toolkit.git 9ba50b65c4944f2a02cf2d4fa835d3a495e9b1d1
git -C "$dependency_root" checkout --detach FETCH_HEAD
studio=src/tfm_toolkit/tools/evaluation/rolling_forecast_backtests/studio
"$PY" -c 'import json,sys; p=json.load(open(sys.argv[1])); p["toolkit_commit"]=sys.argv[3]; json.dump(p,open(sys.argv[2],"w"))' "$studio/native-dependencies.json" "${TMPDIR}/native-dependencies.json" "$source_revision"
"$PY" -c 'import importlib.metadata as m,json,os; json.dump({d.metadata["Name"]:d.version for d in m.distributions(path=[os.environ["TMPDIR"]+"/native-overlay"])},open("/results/native-overlay-versions.json","w"),indent=2)'
if [[ "$arm" == kumo ]]; then
  export HF_HOME="${TMPDIR}/kumo-hf" HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1
  "$PY" -c 'import json,sys; from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.studio.kumo_runtime import prepare_kumo; json.dump(prepare_kumo(sys.argv[1]),open(sys.argv[2],"w"),indent=2)' "$HF_HOME" /results/kumo-checkpoint.json
  export HF_HUB_OFFLINE=1
fi
"$PY" "$studio/native_workload.py" "${TMPDIR}/native-dependencies.json" "$dependency_root" "${2:-}" "$arm"
