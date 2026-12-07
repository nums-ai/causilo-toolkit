#!/usr/bin/env bash
# Run from the committed project in the approved tabular-eval-runtime:v1 image.
set -euo pipefail
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3
runtime=/opt/tabular-eval/runtime
registry="$runtime/registry.json"
runtime_python="$("$runtime/controller/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["beyondarena"]["python"])' "$registry")"
scratch="$(mktemp -d /tmp/tfm-calibration-runtime.XXXXXX)"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# The runtime supplies the inference stack; this project supplies its SDK pin.
export CALIBRATION_PROVIDER_DIR="$scratch/provider-deps"
"$runtime_python" - <<'PY'
import hashlib, io, os, pathlib, stat, urllib.request, zipfile
url = "https://files.pythonhosted.org/packages/88/a1/c9c9ff9f90b7f49ee63529572054eef6ef7d5d76b757eb181ebb628d1d70/causilo-1.5.1-py3-none-any.whl"
blob = urllib.request.urlopen(url, timeout=60).read()
expected = "9d4c82528162404d77612ea5fde71978417ae708e1c278e2723ae499d7f27e77"
if hashlib.sha256(blob).hexdigest() != expected:
    raise ValueError("Pinned provider wheel checksum mismatch.")
target = pathlib.Path(os.environ["CALIBRATION_PROVIDER_DIR"])
target.mkdir(parents=True)
with zipfile.ZipFile(io.BytesIO(blob)) as wheel:
    for entry in wheel.infolist():
        path = pathlib.PurePosixPath(entry.filename)
        if path.is_absolute() or ".." in path.parts or stat.S_ISLNK(entry.external_attr >> 16):
            raise ValueError("Unsafe entry in provider wheel.")
    wheel.extractall(target)
print("Verified pure-Python causilo 1.5.1 wheel", expected, flush=True)
PY
export PYTHONPATH="$scratch/provider-deps:$PYTHONPATH"
"$runtime_python" -c 'from importlib.metadata import version; assert version("scikit-learn")=="1.9.1" and version("scipy")=="1.18.1"; import causilo; print("Registered runtime and SDK imports verified")'
export HF_HUB_CACHE=/inputs/causilo-weights/data/hub HF_HUB_OFFLINE=1
# The committed manifest bounds this entire script, including dependency setup.
exec "$runtime_python" -u \
    -m tfm_toolkit.tools.decision.classification_probability_calibration.studio_smoke "$@"
